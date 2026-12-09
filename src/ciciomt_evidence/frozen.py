"""Load the existing canonical decoder, never modify or shadow it on sys.path."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

FROZEN_SHA256 = '8287b084a9fefbecaecbbc44c019dc07310a1b0311c7e234a7f7347c57e2575f'
path = Path(__file__).with_name('canonical_decoder.py')
raw = path.read_bytes()
if sha256(raw).hexdigest() != FROZEN_SHA256:
    raise RuntimeError('FROZEN_DECODER_IDENTITY_MISMATCH')
name = '_ciciomt2024_verified_decoder'
spec = importlib.util.spec_from_file_location(name, path)
frozen = importlib.util.module_from_spec(spec)
sys.modules[name] = frozen
# Execute exactly the bytes verified above, avoiding a second file read.
exec(compile(raw, str(path), 'exec'), frozen.__dict__)
