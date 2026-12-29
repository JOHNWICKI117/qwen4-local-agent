"""Optional Strata entry point. Loads the existing local control runtime only."""
from pathlib import Path
import inspect
import os
import sys


def main():
    root = Path(os.environ['QWEN_STRATA_CONTROL']).resolve(strict=True)
    if not (root / 'serve' / 'server.py').is_file():
        raise SystemExit('QWEN_STRATA_CONTROL must point to the local Strata control directory')
    sys.path[:0] = [str(root), str(root/'tools'), str(Path(__file__).resolve().parent)]
    from serve import server
    from round_budget import install
    from call_limit import configured_calls
    configured_calls()
    expected = ('svc', 'hub', 'messages', 'tools', 'kw', 'ids', 'thinking',
                'max_new', 'max_req', 'sampling', 'cancel', 'mcp_names')
    if tuple(inspect.signature(server.run_with_mcp).parameters) != expected:
        raise SystemExit('Unsupported MCP loop. Check the Strata version and run the integration tests.')
    install(server)
    return server.main()


if __name__ == '__main__':
    sys.exit(main())
