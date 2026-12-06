"""Keep user-facing local documentation and image links usable in a checkout or ZIP."""
import re
from pathlib import Path
from urllib.parse import unquote, urlparse


def test_local_documentation_targets_exist():
    root = Path(__file__).parents[1]
    files = [root/'README.md', root/'PROJECT_BIBLE.md', *(root/'docs').rglob('*.md'),
             root/'plugins/README.md', *(root/'plugins/Cattery/WAFT').glob('*.md')]
    missing = []
    for path in files:
        for match in re.finditer(r'!?\[[^\]]*\]\(([^)\s]+)(?:\s+[^)]*)?\)',
                                 path.read_text(encoding='utf-8')):
            target = match.group(1).strip('<>')
            if urlparse(target).scheme or target.startswith('#'):
                continue
            target = unquote(target.split('#')[0])
            if target and not (path.parent/target).exists():
                missing.append(f'{path.relative_to(root)}: {target}')
    assert not missing, '\n'.join(missing)


def test_ltx_home_and_node_gallery_link_each_render():
    root = Path(__file__).parents[1]
    for path in (root / "README.md", root / "docs/NODES.md"):
        markdown = path.read_text(encoding="utf-8")
        assert "LTX Inpaint (Beta)" not in markdown
        assert "MINIMAX_INPAINT.md" in markdown
        for title, clip in (("LTX Alpha Gen", "alpha"), ("LTX Clean Plate", "clean-plate")):
            heading = re.search(rf"^#{{2,3}} {re.escape(title)}$", markdown, re.MULTILINE)
            assert heading is not None, (path, title)
            section = re.split(r"^#{1,3} ", markdown[heading.end():], maxsplit=1, flags=re.MULTILINE)[0]
            assert f"ltx-pf0061/{clip}.jpg" in section and f"ltx-pf0061/{clip}.mp4" in section
