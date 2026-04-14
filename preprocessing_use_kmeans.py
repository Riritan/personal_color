import subprocess, os, sys

SEASONS = ["spring","summer","fall","winter"]
ROOT = "./all_dataset"
OUT  = "./out_all_kmeans"

os.makedirs(OUT, exist_ok=True)

def run(season):
    inp = os.path.join(ROOT, season)
    out = os.path.join(OUT, season)
    cmd = [
        sys.executable, "personal_color_preprocess_use_kmeans.py",
        "--input", inp, "--output", out, "--label", season
    ]
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd)

for s in SEASONS:
    run(s)

# merge
head_written = False
with open(os.path.join(OUT,"all_features_lab.csv"), "w", encoding="utf-8") as fout:
    for s in SEASONS:
        p = os.path.join(OUT, s, "features_with_clusters.csv")
        with open(p, "r", encoding="utf-8") as fin:
            lines = fin.read().splitlines()
            if not head_written:
                fout.write(lines[0]+"\n")
                head_written = True
            for line in lines[1:]:
                fout.write(line+"\n")
print("Saved:", os.path.join(OUT,"all_features_lab.csv"))
