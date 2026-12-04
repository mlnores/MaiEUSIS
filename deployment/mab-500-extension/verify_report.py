#!/usr/bin/env python3
"""Check analysis replay, offline controller and original-report preservation."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'deployment/paired-support-report'))
import report_data as data


def main():
    root = ROOT / 'reports/mab-500-extension/20261204'
    html_receipt = data.checked(data.read(root / 'HTML_DERIVATION.json'))
    # The first render preceded a second, independent complete aggregation.
    # Equality of these hashes proves that numeric outputs and audits replayed.
    data.require(html_receipt['results_sha256'] == data.sha(root / 'results.json'), 'Numeric aggregation replay changed')
    data.require(html_receipt['analysis_sha256'] == data.sha(root / 'ANALYSIS.json'), 'Analysis receipt replay changed')
    data.require(html_receipt['html_sha256'] == data.sha(root / 'report.html'), 'Changed rendered HTML')
    data.require(html_receipt['renderer_sha256'] == data.sha(HERE / 'render_report.py'), 'Changed renderer')
    prior = ROOT / 'reports/paired-support-comparison/20261204'
    earlier = data.checked(data.read(prior / 'VISUAL_DERIVATION.json'))
    data.require(earlier['html_sha256'] == data.sha(prior / 'visual_report.html'), 'Earlier HTML report changed')
    command = ['node', str(HERE / 'test_html.cjs'), str(root / 'report.html')]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    controls = json.loads(result.stdout)
    data.require(controls['passed'] and controls['control_combinations'] == 120, 'Controller verification incomplete')
    tests = subprocess.run([str(ROOT / '.venv/bin/python'), '-B', '-m', 'unittest', 'discover',
                            '-s', str(HERE), '-p', 'test_*.py', '-v'], check=True, capture_output=True, text=True)
    receipt = data.seal({'passed': True, 'numeric_aggregation_replayed_identically': True,
                        'prior_html_report_unchanged': True, 'controller': controls,
                        'boundary_tests_passed': True, 'boundary_test_output': tests.stdout + tests.stderr,
                        'html_derivation_sha256': data.sha(root / 'HTML_DERIVATION.json'),
                        'code_sha256': {name: data.sha(HERE / name) for name in ('verify_report.py', 'test_html.cjs', 'test_extension.py')},
                        'browser_screenshot_verified': False})
    data.write(root / 'QUALITY.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ('boundary_test_output', 'code_sha256')}, indent=2))


if __name__ == '__main__':
    main()
