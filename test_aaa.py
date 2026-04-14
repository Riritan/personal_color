import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

# ==============================
# 설정
# ==============================
test_dir = "./split_all_dataset/test"
model_path = "./runs/resnet18_personalcolor_20250814_141318_normal/best_resnet18.pth"
batch_size = 32
num_classes = 4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==============================
# 데이터 전처리
# ==============================
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(test_dir, transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ==============================
# 모델 불러오기
# ==============================
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ==============================
# 테스트
# ==============================
correct = 0
total = 0
predictions = []
true_labels = []

with torch.no_grad():
    for inputs, labels in tqdm(test_loader, desc="Testing"):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())

# ==============================
# 정확도
# ==============================
accuracy = correct / total
print(f"✅ Test Accuracy: {accuracy * 100:.2f}%")

# ==============================
# CSV 저장
# ==============================
img_paths = [path for path, _ in test_dataset.samples]
pred_labels = [test_dataset.classes[p] for p in predictions]

df = pd.DataFrame({"image_path": img_paths, "predicted_label": pred_labels})
os.makedirs("results/rrr", exist_ok=True)
df.to_csv("results/rrr/test_predictions.csv", index=False, encoding="utf-8-sig")

# ==============================
# Confusion Matrix (시각화)
# ==============================
cm = confusion_matrix(true_labels, predictions)
classes = test_dataset.classes

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

# 색상바
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("", rotation=-90, va="bottom")

# 축 설정
ax.set(
    xticks=np.arange(len(classes)),
    yticks=np.arange(len(classes)),
    xticklabels=classes,
    yticklabels=classes,
    ylabel="True label",
    xlabel="Predicted label",
    title=f"Confusion Matrix (Acc: {accuracy*100:.2f}%)"
)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# 셀 내부 텍스트
fmt = 'd'
thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")

fig.tight_layout()
plt.savefig("results/rrr/confusion_matrix_test.png", dpi=300)
plt.show()
