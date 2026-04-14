# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader
# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.metrics import precision_recall_curve, average_precision_score

# # -----------------------
# # 1. FusionNet 정의 (예시)
# # -----------------------
# class FusionNet(nn.Module):
#     def __init__(self, num_classes=4, csv_dim=9, use_csv=True):
#         super(FusionNet, self).__init__()
#         self.use_csv = use_csv

#         # 이미지 인코더
#         self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.fc_img = nn.Linear(32*16*16, 128)

#         # CSV 인코더
#         if self.use_csv:
#             self.csv_mlp = nn.Sequential(
#                 nn.Linear(csv_dim, 32),
#                 nn.ReLU(),
#                 nn.Linear(32, 16)
#             )
#             fusion_input_dim = 128 + 16
#         else:
#             fusion_input_dim = 128

#         # 최종 결합층
#         self.fc_fusion = nn.Linear(fusion_input_dim, num_classes)

#     def forward(self, x_img, x_csv=None):
#         x = self.pool(F.relu(self.conv1(x_img)))
#         x = x.view(x.size(0), -1)
#         x = F.relu(self.fc_img(x))

#         if self.use_csv and x_csv is not None:
#             x_csv = self.csv_mlp(x_csv)
#             x = torch.cat((x, x_csv), dim=1)

#         out = self.fc_fusion(x)
#         return out


# # -----------------------
# # 2. 데이터셋 로드 (예시)
# # -----------------------
# # TODO: 실제 사용 중인 Dataset 클래스로 교체
# from torchvision import datasets, transforms

# transform = transforms.Compose([
#     transforms.Resize((32, 32)),  # FusionNet 입력 크기에 맞추기
#     transforms.ToTensor()
# ])

# # 임시 예시: CIFAR10 대신 실제 퍼스널컬러 데이터셋 사용
# test_dataset = datasets.FakeData(transform=transform, size=100)
# test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# # -----------------------
# # 3. 모델 로드
# # -----------------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = FusionNet(num_classes=4, csv_dim=9)
# # model.load_state_dict(torch.load("fusionnet.pth", map_location=device))  # 실제 학습된 가중치 로드
# model.to(device)
# model.eval()

# # -----------------------
# # 4. 예측 수행 (확률 추출)
# # -----------------------
# all_labels = []
# all_preds = []
# all_probs = []

# with torch.no_grad():
#     for images, labels in test_loader:
#         images = images.to(device)

#         outputs = model(images)                # (batch, num_classes)
#         probs = F.softmax(outputs, dim=1)      # 확률 변환
#         preds = probs.argmax(dim=1)

#         all_labels.extend(labels.cpu().numpy())
#         all_preds.extend(preds.cpu().numpy())
#         all_probs.extend(probs.cpu().numpy())

# # -----------------------
# # 5. CSV 저장
# # -----------------------
# classes = ["fall", "spring", "summer", "winter"]

# df = pd.DataFrame(all_probs, columns=[f"prob_{c}" for c in classes])
# df["true_label"] = [classes[i % len(classes)] for i in all_labels]  # TODO: 실제 라벨 매핑
# df["pred_label"] = [classes[i % len(classes)] for i in all_preds]

# df.to_csv("predictions_with_proba.csv", index=False)
# print("✅ predictions_with_proba.csv 저장 완료")

# # -----------------------
# # 6. Precision-Recall Curve 시각화
# # -----------------------
# df = pd.read_csv("predictions_with_proba.csv")

# plt.figure(figsize=(7,5))
# for c in classes:
#     y_true_bin = (df["true_label"] == c).astype(int)
#     y_score = df[f"prob_{c}"]

#     precision, recall, _ = precision_recall_curve(y_true_bin, y_score)
#     ap = average_precision_score(y_true_bin, y_score)

#     plt.plot(recall, precision, label=f"{c} (AP={ap:.2f})")

# plt.xlabel("Recall")
# plt.ylabel("Precision")
# plt.title("Precision-Recall Curves per Class")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import glob, os

file_list = glob.glob("test_results/*/predictions.csv")

results = []

for file in file_list:
    df = pd.read_csv(file)
    y_true = df["true_label"]
    y_pred = df["predicted_label"]

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro")
    rec  = recall_score(y_true, y_pred, average="macro")
    f1   = f1_score(y_true, y_pred, average="macro")

    results.append([os.path.basename(os.path.dirname(file)), acc, prec, rec, f1])

# DataFrame으로 정리
import pandas as pd
df_results = pd.DataFrame(results, columns=["Experiment", "Accuracy", "Precision", "Recall", "F1-score"])
print(df_results)
df_results.to_csv("results_summary.csv", index=False)