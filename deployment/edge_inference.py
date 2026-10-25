"""Offline CLI entry point. This file never imports TensorFlow or Keras."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description='Offline unified CT analysis')
    parser.add_argument('task', choices=['all'])
    parser.add_argument('input_file', type=Path)
    args = parser.parse_args()
    from deployment.combined_inference import analyze_scan
    from deployment.edge_runtime import OUT_DIR
    from deployment.reporting import build_text_report
    path = args.input_file.resolve()
    try:
        result = analyze_scan(path)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        report = OUT_DIR / f'{path.stem}_all_result.json'
        report.write_text(json.dumps(result, indent=2), encoding='utf-8')
        report.with_suffix('.txt').write_text(build_text_report(result), encoding='utf-8')
        print(json.dumps(result, indent=2))
    except Exception as exc:
        print(f'CT analysis failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
