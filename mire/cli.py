from __future__ import annotations
import argparse
from pathlib import Path

from .pipelines import build_er_rules, build_meta_rules, transfer_meta_rules, infer

def main():
    parser = argparse.ArgumentParser(prog="mire")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("build-er-rules", help="IRGE: build ER instance rules")
    p1.add_argument("--demo-size", type=int, default=700)
    p1.add_argument("--limit", type=int, default=10000)
    p1.add_argument("--encoder-path", type=str, default="./all-MiniLM-L6-v2")
    p1.add_argument("--out-dir", type=str, default="artifacts/rules/er_rules")

    p2 = sub.add_parser("build-meta-rules", help="HAMG: cluster ER rules and build meta rules")
    p2.add_argument("--er-rules-path", type=str, required=True)
    p2.add_argument("--demo-size", type=int, default=700)
    p2.add_argument("--encoder-path", type=str, default="./all-MiniLM-L6-v2")
    p2.add_argument("--out-dir", type=str, default="artifacts/rules/meta_rules")

    p3 = sub.add_parser("transfer-meta-rules", help="TARR rewrite: transfer meta rules to EL/EA")
    p3.add_argument("--meta-rules-path", type=str, required=True)
    p3.add_argument("--target-task", type=str, choices=["EL", "EA"], required=True)
    p3.add_argument("--out-dir", type=str, default="artifacts/rules/meta_task_rules")

    p4 = sub.add_parser("infer", help="Inference with rule retrieval")
    p4.add_argument("--meta-task-rules-path", type=str, required=True)
    p4.add_argument("--task", type=str, choices=["ER", "EL", "EA"], required=True)
    p4.add_argument("--dataset-index", type=int, required=True)
    p4.add_argument("--top-k", type=int, default=4)
    p4.add_argument("--limit", type=int, default=10000)
    p4.add_argument("--encoder-path", type=str, default="./all-MiniLM-L6-v2")
    p4.add_argument("--out-dir", type=str, default="artifacts/predictions")

    args = parser.parse_args()

    if args.cmd == "build-er-rules":
        path = build_er_rules.run(demo_size=args.demo_size, limit=args.limit, encoder_path=args.encoder_path, out_dir=args.out_dir)
        print(path)
    elif args.cmd == "build-meta-rules":
        path = build_meta_rules.run(er_rules_path=args.er_rules_path, demo_size=args.demo_size, encoder_path=args.encoder_path, out_dir=args.out_dir)
        print(path)
    elif args.cmd == "transfer-meta-rules":
        path = transfer_meta_rules.run(meta_rules_path=args.meta_rules_path, target_task=args.target_task, out_dir=args.out_dir)
        print(path)
    elif args.cmd == "infer":
        pred_path, metrics_path, metrics = infer.run(
            meta_task_rules_path=args.meta_task_rules_path,
            task=args.task,
            dataset_index=args.dataset_index,
            top_k=args.top_k,
            limit=args.limit,
            encoder_path=args.encoder_path,
            out_dir=args.out_dir,
        )
        print(pred_path)
        print(metrics_path)
        print(metrics)

if __name__ == "__main__":
    main()
