from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
expected=json.loads((ROOT/'mpc_release/source_sha256.json').read_text())
bad=[name for name,h in expected.items() if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h]
print(f'{len(expected)-len(bad)}/{len(expected)} frozen files match')
for name in bad:print('MISMATCH',name)
sys.exit(bool(bad))
