import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import csv

# ----- FusionNet 정의 -----
class FusionNetEfficientNetB0(nn.Module):
    def __init__(self, num_classes, csv_dim=10):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_f = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.csv_mlp = nn.Sequential(
            nn.Linear(csv_dim, 32),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(32),
            nn.Dropout(p=0.1),
        )
        self.classifier = nn.Linear(in_f + 32, num_classes)

    def forward(self, x_img, x_csv):
        f_img = self.backbone(x_img)
        f_csv = self.csv_mlp(x_csv)
        return self.classifier(torch.cat([f_img, f_csv], dim=1))



# ====== 설정 ======
test_dir = "./split_all_dataset/test"
model_path = "./runs/efficientnetb0/efficientnetb0_personalcolor_kmeans_20250902_195030/best_resnet18_kmeans.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join("test_results", f"fusionnet_efficientnetb0_no_csv_{timestamp}")
os.makedirs(OUT_DIR, exist_ok=True)

# ====== 데이터 로더 ======
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
test_dataset = datasets.ImageFolder(test_dir, transform=transform_test)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# ====== 모델 로드 ======
num_classes = len(test_dataset.classes)
model = FusionNetEfficientNetB0(num_classes=num_classes, csv_dim=10).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ====== 테스트 ======
all_labels, all_preds = [], []
with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc="Testing"):
        imgs = imgs.to(device)
        zeros_csv = torch.zeros(imgs.size(0), 10).to(device)  # CSV 없이 0벡터
        outputs = model(imgs, zeros_csv)
        _, preds = outputs.max(1)
        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())

# ====== 정확도 계산 ======
accuracy = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
print(f"✅ Test Accuracy: {accuracy:.2f}%")

# ====== Classification Report 저장 ======
report_txt = classification_report(all_labels, all_preds, target_names=test_dataset.classes, digits=4)
print(report_txt)

# txt 저장
with open(os.path.join(OUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test Accuracy: {accuracy:.2f}%\n\n")
    f.write(report_txt)

# csv 저장 (표 형태)
report_dict = classification_report(all_labels, all_preds, target_names=test_dataset.classes, digits=4, output_dict=True)
df_report = pd.DataFrame(report_dict).transpose()
df_report.to_csv(os.path.join(OUT_DIR, "classification_report.csv"), encoding="utf-8-sig")

# ====== Confusion Matrix 저장 ======
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_dataset.classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title(f"Confusion Matrix (Acc: {accuracy:.2f}%)")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"))
plt.close()

# ====== 예측 결과 CSV 저장 ======
with open(os.path.join(OUT_DIR, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["index", "true_label", "predicted_label", "correct"])
    for idx, (true, pred) in enumerate(zip(all_labels, all_preds)):
        writer.writerow([idx, test_dataset.classes[true], test_dataset.classes[pred], int(true == pred)])

print(f"📂 결과 저장 완료: {OUT_DIR}")
