"""Checks that the code works, using SYNTHETIC rows with the same columns as the Kaggle files.
These are NOT real data and their results must never be used in the report.
Run:  python tests/smoke_test.py
"""
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS = {"Test Audio": "headphones speaker bluetooth earbuds bass microphone",
         "Test Kitchen": "pan knife blender cooking pot spatula",
         "Test Toys": "puzzle doll blocks kids game plush",
         "Test Garden": "hose shovel seeds planter soil gloves"}


def make(folder):
    random.seed(1)
    with open(folder / "amazon_categories.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category_name"])
        w.writerows(enumerate(WORDS, 1))
    with open(folder / "amazon_products.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("asin,title,imgUrl,productURL,stars,reviews,price,listPrice,category_id,"
                   "isBestSeller,boughtInLastMonth".split(","))
        i = 0
        for cid, words in enumerate(WORDS.values(), 1):
            for _ in range(200):
                i += 1
                picked = random.sample(words.split(), 3) + random.sample(
                    ["new", "black", "large", "set", "premium", "small"], 2)
                title = f'Synthetic {" ".join(picked)}, 12" model {i}'
                w.writerow([f"T{i:06d}", title, "", "https://example.com",
                            random.choice([0, 3.2, 4.1, 4.8]), random.randint(0, 50),
                            random.choice([0, 7.5, 19.9, 45, 80, 200, 700]), 0, cid,
                            random.choice(["True", "False", "False"]), random.choice([0, 50, 100])])
        w.writerow(["T000001", "Synthetic duplicate id row", "", "", 4, 1, 5, 0, 1, "False", 0])
        w.writerow(["T999999", "", "", "", "bad", "", "", "", 1, "False", ""])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make(tmp)
        extra = sys.argv[1:]
        out = tmp / "results"
        subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), "--data-dir", str(tmp),
                        "--output-dir", str(out), *extra], check=True, cwd=ROOT)
        assert (out / "summary.json").exists() and (out / "model.npz").exists()
        assert list(out.glob("*.docx")) and list(out.glob("*.pptx"))
        print("\nSMOKE TEST PASSED (synthetic data only).")
