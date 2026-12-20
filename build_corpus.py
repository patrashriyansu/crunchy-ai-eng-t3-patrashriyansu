"""Build a public Python API reference corpus from installed stdlib docstrings."""
import importlib
import inspect
import json
from pathlib import Path
import re

MODULES = """abc argparse array ast asyncio base64 binascii bisect bz2 calendar cmath cmd code codecs collections collections.abc colorsys compileall concurrent.futures configparser contextlib contextvars copy copyreg csv ctypes dataclasses datetime decimal difflib dis doctest email enum errno fnmatch fractions functools gc getopt getpass gettext glob gzip hashlib heapq hmac html html.parser http http.client http.cookies http.server importlib importlib.util inspect io ipaddress itertools json keyword linecache locale logging lzma mailbox math mimetypes mmap multiprocessing numbers operator optparse os os.path pathlib pickle pickletools platform pprint queue random re reprlib secrets select selectors shelve shlex shutil signal socket socketserver sqlite3 ssl stat statistics string stringprep struct subprocess sys tempfile textwrap threading time timeit tokenize traceback types typing unicodedata unittest urllib.parse urllib.request uuid warnings wave weakref xml.etree.ElementTree zipfile zlib zoneinfo""".split()


def clean(s):
    return re.sub(r"[A-Za-z]:[\\/][^\s]+", "<local path>", s).strip()


def main():
    docs = []
    for name in MODULES:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        sections = [f"Python module {name}\n{clean(inspect.getdoc(mod) or '')}"]
        for symbol, obj in inspect.getmembers(mod):
            if symbol.startswith("_") or not (inspect.isroutine(obj) or inspect.isclass(obj)):
                continue
            doc = inspect.getdoc(obj)
            if doc:
                sections.append(f"{name}.{symbol}\n{clean(doc)[:1200]}")
        docs.append({"id": name, "text": "\n\n".join(sections)})
    path = Path(__file__).with_name("corpus.json")
    path.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(docs), "documents", path)


if __name__ == "__main__":
    main()
