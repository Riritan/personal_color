# train_with_seed.py
import os, csv, json, numpy as np, matplotlib.pyplot as plt, random
from datetime import datetime

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

# ====================== 설정 ======================
SEED = 1000  # 원하는 값으로 변경 가능 (예: 0, 123, 2024 등)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)  # <<< 시드 고정

train_dir = "./split_all_dataset/train"
val_dir   = "./split_all_dataset/val"
csv_path  = "./out_all_kmeans/all_features_lab.csv"   # K-means 전처리 CSV 경로
batch_size = 16
num_epochs = 100
learning_rate = 0.001
num_workers = 0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 결과 폴더
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join("runs", f"resnet18_personalcolor_kmeans_{timestamp}")
os.makedirs(OUT_DIR, exist_ok=True)

# CSV feature dimension (L,a,b 9개 + cluster 1개)
CSV_DIM = 10

# ================== CSV 특성 로더(정화/표준화) ==================
def load_and_clean_csv(csv_path):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            if r.get("status","ok") != "ok":  # 실패 샘플 제외
                continue
            try:
                feat = np.array([
                    float(r["L_left"]),  float(r["a_left"]),  float(r["b_left"]),
                    float(r["L_right"]), float(r["a_right"]), float(r["b_right"]),
                    float(r["L_chin"]),  float(r["a_chin"]),  float(r["b_chin"]),
                    float(r["cluster"])   # K-means cluster index 추가
                ], dtype=np.float32)
            except Exception:
                continue
            rows.append((os.path.basename(r["path"]), feat))

    if not rows:
        raise RuntimeError("CSV에서 유효한 행을 찾지 못했습니다.")

    keys = [k for k,_ in rows]
    feats = np.stack([v for _,v in rows], axis=0)  # [N,10]

    # NaN/Inf 정화 → 중앙값 대치
    mask_bad = ~np.isfinite(feats)
    if mask_bad.any():
        med = np.nanmedian(np.where(np.isfinite(feats), feats, np.nan), axis=0)
        for j in range(feats.shape[1]):
            col = feats[:, j]
            bad = ~np.isfinite(col)
            col[bad] = med[j] if np.isfinite(med[j]) else 0.0
            feats[:, j] = col

    # 표준화 (cluster 포함)
    mean = feats.mean(axis=0)
    std  = feats.std(axis=0)
    std[std < 1e-6] = 1.0
    feats_std = (feats - mean) / std

    # 매핑 생성
    feat_map = {}
    for k, v in zip(keys, feats_std):
        feat_map[k] = v.astype(np.float32)

    stats = {"mean": mean.tolist(), "std": std.tolist()}
    return feat_map, stats

csv_feat_map, csv_stats = load_and_clean_csv(csv_path)
with open(os.path.join(OUT_DIR, "csv_stats.json"), "w", encoding="utf-8") as f:
    json.dump(csv_stats, f, indent=2)

# ============= 커스텀 Dataset (이미지+CSV) ============ #
class ImageFolderWithCSV(datasets.ImageFolder):
    def __init__(self, root, csv_feat_map, transform=None):
        super().__init__(root, transform=transform)
        self.csv_feat_map = csv_feat_map
        self.csv_dim = CSV_DIM

    def __getitem__(self, index):
        path, target = self.samples[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)

        key = os.path.basename(path)
        feat = self.csv_feat_map.get(key, np.zeros(self.csv_dim, dtype=np.float32))
        feat = torch.from_numpy(feat)  # 이미 표준화된 값

        return img, feat, target

# ================== 데이터 변환/로더 ==================
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_dataset = ImageFolderWithCSV(train_dir, csv_feat_map, transform=transform_train)
val_dataset   = ImageFolderWithCSV(val_dir,   csv_feat_map, transform=transform_val)
num_classes   = len(train_dataset.classes)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=(device.type=="cuda"))
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=(device.type=="cuda"))

with open(os.path.join(OUT_DIR, "classes.txt"), "w", encoding="utf-8") as f:
    for c in train_dataset.classes: f.write(c + "\n")

# ================== Fusion 모델 정의 ==================
class FusionNet(nn.Module):
    def __init__(self, num_classes, csv_dim=CSV_DIM):
        super().__init__()
        self.backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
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

model = FusionNet(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ==================== 학습 루프 =======================
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
best_val_acc = -1.0

for epoch in range(num_epochs):
    # ---- Train ----
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)

    for images, feats, labels in pbar:
        images = images.to(device)
        feats  = feats.to(device, dtype=torch.float32)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, feats)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total   += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(loss=f"{running_loss/max(1,total):.4f}",
                         acc=f"{100.0*correct/max(1,total):.2f}%")

    train_loss = running_loss / len(train_dataset)
    train_acc  = 100.0 * correct / total

    # ---- Validation ----
    model.eval()
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    all_labels, all_preds = [], []
    pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]  ", leave=False)
    with torch.no_grad():
        for images, feats, labels in pbar_val:
            images = images.to(device)
            feats  = feats.to(device, dtype=torch.float32)
            labels = labels.to(device)

            outputs = model(images, feats)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            val_total   += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            pbar_val.set_postfix(val_loss=f"{val_running_loss/max(1,val_total):.4f}",
                                 val_acc=f"{100.0*val_correct/max(1,val_total):.2f}%")

    val_loss = val_running_loss / len(val_dataset)
    val_acc  = 100.0 * val_correct / val_total

    train_losses.append(train_loss);  val_losses.append(val_loss)
    train_accuracies.append(train_acc); val_accuracies.append(val_acc)

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # ================== 최종 성능 출력 =====================
    print(f"[Seed {SEED}] 최종 Val Acc: {val_acc:.2f}% | Best Val Acc: {best_val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_resnet18_kmeans.pth"))

# ================== 그래프/혼동행렬 저장 =================
plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.plot(train_losses, label="Train Loss"); plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss over Epochs"); plt.legend()
plt.subplot(1,2,2); plt.plot(train_accuracies, label="Train Acc"); plt.plot(val_accuracies, label="Val Acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.title("Accuracy over Epochs"); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_validation_graph.png")); plt.close()

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=train_dataset.classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45); plt.title("Confusion Matrix")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png")); plt.close()

# ================== 모델/로그 저장 =====================
torch.save(model.state_dict(), os.path.join(OUT_DIR, "last_resnet18_kmeans.pth"))
np.save(os.path.join(OUT_DIR, "train_losses.npy"), np.array(train_losses))
np.save(os.path.join(OUT_DIR, "val_losses.npy"),   np.array(val_losses))
np.save(os.path.join(OUT_DIR, "train_accs.npy"),   np.array(train_accuracies))
np.save(os.path.join(OUT_DIR, "val_accs.npy"),     np.array(val_accuracies))
print(f"✅ 학습 완료! 결과 저장 폴더: {OUT_DIR}")