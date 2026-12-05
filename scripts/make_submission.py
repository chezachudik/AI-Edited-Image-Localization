"""Write the Kaggle submission CSV with RLE-encoded predictions.

Usage (from the repo root):
  python -m scripts.make_submission --checkpoint checkpoints/model.pth --images <test image folder> \
      --template <dataset>/test.csv --out outputs/submission.csv
"""

import argparse

from src.inference import predict_folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--template", help="CSV whose rows and columns the submission must follow (test.csv)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    n = predict_folder(args.checkpoint, args.images, args.out, args.template)
    print(f"wrote {args.out} with {n} predictions")


if __name__ == "__main__":
    main()
