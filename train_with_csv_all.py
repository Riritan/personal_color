import os, csv, json, numpy as np, matplotlib.pyplot as plt
from datetime import datetime

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

# ====================== 설정 ======================
train_dir = "./split_all_dataset/train"
val_dir   = "./split_all_dataset/val"
csv_path  = "./out_all/all_features_lab.csv"   # 전처리 CSV 경로
batch_size = 16
num_epochs = 100
learning_rate = 0.001
num_workers = 0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 결과 폴더
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join("runs", f"resnet18_personalcolor_fusion_{timestamp}")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_DIM = 9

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
                ], dtype=np.float32)
            except Exception:
                continue
            rows.append((os.path.basename(r["path"]), feat))

    if not rows:
        raise RuntimeError("CSV에서 유효한 행을 찾지 못했습니다.")

    keys = [k for k,_ in rows]
    feats = np.stack([v for _,v in rows], axis=0)  # [N,9]

    # NaN/Inf 정화 -> 중앙값 대치
    mask_bad = ~np.isfinite(feats)
    if mask_bad.any():
        med = np.nanmedian(np.where(np.isfinite(feats), feats, np.nan), axis=0)
        for j in range(feats.shape[1]):
            col = feats[:, j]
            bad = ~np.isfinite(col)
            col[bad] = med[j] if np.isfinite(med[j]) else 0.0
            feats[:, j] = col

    # 표준화(평균0, 표준편차1)
    mean = feats.mean(axis=0)
    std  = feats.std(axis=0)
    std[std < 1e-6] = 1.0
    feats_std = (feats - mean) / std

    # 매핑 생성
    feat_map = {}
    dup = set()
    for k, v in zip(keys, feats_std):
        if k in feat_map: dup.add(k)
        else: feat_map[k] = v.astype(np.float32)

    if dup:
        print(f"[WARN] CSV에 중복 파일명 {len(dup)}개 감지(첫 항목 사용): {list(dup)[:5]}")

    stats = {"mean": mean.tolist(), "std": std.tolist()}
    return feat_map, stats

csv_feat_map, csv_stats = load_and_clean_csv(csv_path)
with open(os.path.join(OUT_DIR, "csv_stats.json"), "w", encoding="utf-8") as f:
    json.dump(csv_stats, f, indent=2)

# ============= 커스텀 Dataset (이미지+CSV) ============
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
        feat = self.csv_feat_map.get(key, None)
        if feat is None:
            feat = np.zeros(self.csv_dim, dtype=np.float32)
        feat = torch.from_numpy(feat)  # 이미 표준화된 값

        return img, feat, target

# ================== 데이터 변환/로더 ==================
# A4가 포함되어 있다면 RandomHorizontalFlip 제거 권장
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
            nn.BatchNorm1d(32),  # 정화된 입력이므로 BN 유지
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

# ================== 학습/로그 준비 ==================
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
best_val_acc = -1.0

with open(os.path.join(OUT_DIR, "config.json"), "w", encoding="utf-8") as f:
    json.dump({
        "train_dir": train_dir, "val_dir": val_dir, "csv_path": csv_path,
        "batch_size": batch_size, "num_epochs": num_epochs,
        "learning_rate": learning_rate, "num_workers": num_workers,
        "device": str(device), "num_classes": num_classes,
        "classes": train_dataset.classes, "csv_dim": CSV_DIM
    }, f, ensure_ascii=False, indent=2)

# ==================== 학습 루프 =======================
for epoch in range(num_epochs):
    # ---- Train ----
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)

    for images, feats, labels in pbar:
        images = images.to(device)
        feats  = feats.to(device, dtype=torch.float32)
        labels = labels.to(device)

        # 안전장치: 혹시 모를 NaN/Inf 제거
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        optimizer.zero_grad()
        outputs = model(images, feats)
        loss = criterion(outputs, labels)
        if torch.isnan(loss):
            raise RuntimeError("Loss became NaN. Check input features again.")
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
            feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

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
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
          f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(OUT_DIR, "best_resnet18_fusion.pth"))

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
torch.save(model.state_dict(), os.path.join(OUT_DIR, "last_resnet18_fusion.pth"))
np.save(os.path.join(OUT_DIR, "train_losses.npy"), np.array(train_losses))
np.save(os.path.join(OUT_DIR, "val_losses.npy"),   np.array(val_losses))
np.save(os.path.join(OUT_DIR, "train_accs.npy"),   np.array(train_accuracies))
np.save(os.path.join(OUT_DIR, "val_accs.npy"),     np.array(val_accuracies))
print(f"✅ 학습 완료! 결과 저장 폴더: {OUT_DIR}")
