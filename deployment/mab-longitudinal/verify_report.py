#!/usr/bin/env python3
"""Bind replayed analysis, report controller checks and preserved source page."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'deployment/paired-support-report'))
import report_data as data


def main():
    root = ROOT / 'reports/mab-longitudinal/20261204'
    receipt = data.checked(data.read(root / 'HTML_DERIVATION.json'))
    data.require(receipt['results_sha256'] == data.sha(root / 'results.json'), 'Aggregation replay differs')
    data.require(receipt['analysis_sha256'] == data.sha(root / 'ANALYSIS.json'), 'Analysis receipt replay differs')
    data.require(receipt['html_sha256'] == data.sha(root / 'report.html'), 'Changed rendered page')
    data.require(receipt['renderer_sha256'] == data.sha(HERE / 'render_report.py'), 'Changed rendering code')
    source = ROOT / 'reports/mab-500-extension/20261204'
    prior = data.checked(data.read(source / 'HTML_DERIVATION.json'))
    data.require(prior['html_sha256'] == data.sha(source / 'report.html'), 'Original500-trial HTML changed')
    result = subprocess.run(['node', str(HERE / 'test_html.cjs'), str(root / 'report.html')],
                            capture_output=True, text=True, check=True)
    controls = json.loads(result.stdout)
    data.require(controls['passed'] and controls['control_combinations'] == 150, 'Incomplete chart controls')
    tests = subprocess.run([str(ROOT / '.venv/bin/python'), '-B', '-m', 'unittest', 'discover',
                            '-s', str(HERE), '-p', 'test_*.py', '-v'], capture_output=True, text=True, check=True)
    quality = data.seal({'passed': True, 'numeric_aggregation_replayed_identically': True,
                         'original500_report_unchanged': True, 'controller': controls,
                         'boundary_and_gradient_tests_passed': True,
                         'boundary_test_output': tests.stdout + tests.stderr,
                         'html_derivation_sha256': data.sha(root / 'HTML_DERIVATION.json'),
                         'code_sha256': {n: data.sha(HERE / n) for n in ('verify_report.py', 'test_html.cjs', 'test_calibration.py')},
                         'browser_screenshot_verified': False})
    data.write(root / 'QUALITY.json', quality)
    print(json.dumps({k: v for k, v in quality.items() if k not in ('boundary_test_output', 'code_sha256')}, indent=2))


if __name__ == '__main__':
    main()
