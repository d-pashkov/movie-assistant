"""форматирование кода в файлах Python и ячейках ноутбуков Movie Assistant"""

import ast
import json
import re
import subprocess
import token
import sys
import tomllib
from argparse import ArgumentParser
from pathlib import Path

from asttokens import ASTTokens
from asttokens.util import replace


ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "pyproject.toml").read_text())
STYLE = CONFIG["tool"]["movie-assistant"]["style"]
INDENT = CONFIG["tool"]["ruff"]["indent-width"]

RUFF = Path(sys.executable).with_name(
    "ruff.exe" if sys.platform == "win32" else "ruff"
)


def mark_vertical_lists(
        source: str,
        tree: ast.Module
) -> str:
    """запятая в конце списка заставляет Ruff разнести элементы по строкам"""

    tokens = ASTTokens(
        source,
        tree=tree,
    )

    edits = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and len(node.names) > 1:
            if node.lineno == node.end_lineno:
                start, _ = tokens.get_text_range(node.names[0])
                _, end = tokens.get_text_range(node.names[-1])

                if start and source[:start].rstrip().endswith("import"):
                    edits.extend([(start, start, "("), (end, end, ",)")])

            continue

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            params = node.args
            named = params.posonlyargs + params.args + params.kwonlyargs

            if not (named or params.vararg or params.kwarg):
                continue

            if (
                len(named) == 1 and
                not named[0].annotation and
                not params.vararg and
                not params.kwarg
            ):
                continue

            end = tokens.get_text_range(params)[1]

            if (
                params.posonlyargs and
                not (
                    params.args
                    or params.kwonlyargs
                    or params.vararg
                    or params.kwarg
                )
            ):
                slash = tokens.next_token(
                    tokens.get_token_from_offset(end - 1)
                )

                end = tokens.next_token(slash).endpos

            if not end or source[end:].lstrip().startswith(","):
                continue
        elif isinstance(node, (ast.Call, ast.Dict)):
            if isinstance(node, ast.Call):
                if (
                    len(node.args) + len(node.keywords)
                    < STYLE["vertical-arguments"]
                ):
                    continue

                name = tokens.get_text(node.func).split(".")[-1]
                if name in STYLE["compact-calls"] and not node.keywords:
                    continue
            elif len(node.keys) < 2:
                continue

            _, stop = tokens.get_text_range(node)
            if not stop:
                continue

            last = tokens.prev_token(tokens.get_token_from_offset(stop - 1))
            if last.string == ",":
                continue

            end = last.endpos
        else:
            continue

        edits.append((end, end, ","))

    return replace(
        source,
        edits,
    )


def split_comprehensions(
        source: str
) -> str:
    """в сложных включениях выносим выражение, for и if на отдельные строки"""

    tree = ast.parse(source)

    tokens = ASTTokens(
        source,
        tree=tree,
    )

    edits = []
    occupied = set()

    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            continue

        if node.lineno in occupied:
            continue

        parts = list(tokens.get_tokens(node))
        if not parts or parts[0].string not in ("(", "[", "{"):
            continue

        opening, closing = parts[0], parts[-1]
        one_line = opening.start[0] == closing.start[0]

        if (
            one_line and
            closing.endpos - opening.startpos < 36 and
            not node.generators[0].ifs
        ):
            continue

        base = len(opening.line) - len(opening.line.lstrip())
        inner = "\n" + " " * (base + INDENT)

        if one_line:
            occupied.add(node.lineno)
            edits.append((opening.endpos, parts[1].startpos, inner))

            edits.append(
                (parts[-2].endpos, closing.startpos, "\n" + " " * base)
            )

        for clause in node.generators:
            first = next(tokens.get_tokens(clause))
            previous = tokens.prev_token(first)
            if previous.end[0] == first.start[0]:
                edits.append((previous.endpos, first.startpos, inner))

            for condition in clause.ifs:
                keyword = tokens.prev_token(next(tokens.get_tokens(condition)))
                if keyword.string != "if":
                    continue

                previous = tokens.prev_token(keyword)
                if previous.end[0] == keyword.start[0]:
                    edits.append((previous.endpos, keyword.startpos, inner))

    return replace(
        source,
        edits,
    )


def split_conditions(
        source: str
) -> str:
    """переносим строки после and и or верхнего уровня в условиях if и elif"""

    if not STYLE["split-conditions-after-operator"]:
        return source

    tree = ast.parse(source)

    tokens = ASTTokens(
        source,
        tree=tree,
    )

    width = CONFIG["tool"]["ruff"]["line-length"]
    edits = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue

        test = node.test
        if not isinstance(test, ast.BoolOp) or test.end_lineno == node.lineno:
            continue

        keyword = tokens.get_token(
            node.lineno,
            node.col_offset,
        )

        start, end = tokens.get_text_range(
            test,
            padded=False,
        )

        colon = tokens.find_token(
            tokens.get_token_from_offset(end - 1),
            token.OP,
            ":",
        )

        header = tokens.token_range(
            keyword,
            colon,
            include_extra=True,
        )

        if any(
            part.type == token.COMMENT or part.start[0] != part.end[0]
            for part in header
        ):
            continue

        operator = "and" if isinstance(test.op, ast.And) else "or"
        indent = " " * node.col_offset
        inner = indent + " " * INDENT
        extra = " " * INDENT if test.lineno == node.lineno else ""

        lines = []

        # делим условие по операторам, чтобы сохранить скобки вложенных условий
        for value in test.values:
            if value is test.values[-1]:
                stop = end
                suffix = ""
            else:
                _, last = tokens.get_text_range(value)

                separator = tokens.find_token(
                    tokens.get_token_from_offset(last - 1),
                    token.NAME,
                    operator,
                )

                stop = separator.startpos
                suffix = " " + operator

            part = source[start:stop].strip()

            # Ruff мог перенести только аргумент вызова вместо всего условия
            compact = re.sub(
                r"\(\n +([^\n]*[^,\n])\n *\)",
                r"(\1)",
                part,
            )

            if len(inner + compact + suffix) <= width:
                part = compact

            part = part.replace(
                "\n",
                "\n" + extra,
            )

            lines.append(inner + part + suffix)
            start = stop + len(operator)

        replacement = " (\n" + "\n".join(lines) + "\n" + indent + ")"
        edits.append((keyword.endpos, colon.startpos, replacement))

    return replace(
        source,
        edits,
    )


def vertical_layout(
        source: str,
        original: ast.Module,
        before: list[str]
) -> str:
    """отделяем этапы вычислений пустой строкой и задаём отступ параметров"""

    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)

    breaks = set()
    string_lines = set()
    separate = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)

    for item in ast.walk(tree):
        if isinstance(item, (ast.Constant, ast.JoinedStr)) and item.end_lineno:
            string_lines.update(range(item.lineno, item.end_lineno))

    for old, node in zip(
        ast.walk(original),
        ast.walk(tree),
    ):
        if isinstance(old, ast.Dict) and isinstance(node, ast.Dict):
            for i, key in enumerate(old.keys):
                current = node.keys[i]
                if (
                    i and
                    key and
                    current and
                    key.lineno > 1 and
                    not before[key.lineno - 2].strip()
                ):
                    breaks.add(current.lineno)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if lines[node.lineno - 1].rstrip().endswith("("):
                index = node.lineno
                extra = STYLE["signature-indent"] - INDENT

                for index in range(node.lineno, node.body[0].lineno - 1):
                    if lines[index].startswith(" " * node.col_offset + ")"):
                        break

                    if lines[index].strip() and index not in string_lines:
                        lines[index] = " " * extra + lines[index]

                if index > 0 and lines[index - 1].endswith(",\n"):
                    lines[index - 1] = lines[index - 1][:-2] + "\n"

            if not ast.get_docstring(node):
                breaks.add(node.body[0].lineno)
            elif len(node.body) > 1:
                breaks.add(node.body[1].lineno)

        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue

            for previous, current in zip(
                block,
                block[1:],
            ):
                if getattr(current, "decorator_list", None):
                    continue

                if isinstance(
                    current,
                    (ast.Return, ast.For, ast.While, ast.Try, ast.With),
                ):
                    breaks.add(current.lineno)
                elif isinstance(
                    previous, (ast.If, ast.For, ast.With, ast.Try)
                ):
                    breaks.add(current.lineno)
                elif (
                    STYLE["separate-multiline-statements"] and
                    any(
                        isinstance(statement, separate)
                        and statement.lineno != statement.end_lineno
                        for statement in (previous, current)
                    )
                ):
                    breaks.add(current.lineno)

    for line in breaks:
        while (
            line > 1
            and line - 2 not in string_lines
            and lines[line - 2].lstrip().startswith("#")
        ):
            line -= 1

        if line > 1 and lines[line - 2].strip():
            lines[line - 1] = "\n" + lines[line - 1]

    return "".join(lines)


def format_source(
        source: str
) -> str:

    tree = ast.parse(source)

    result = subprocess.run(
        [RUFF, "format", "--stdin-filename", "source.py", "-"],
        input=mark_vertical_lists(
            source,
            tree,
        ),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )

    formatted = vertical_layout(
        split_conditions(split_comprehensions(result.stdout)),
        tree,
        source.splitlines(),
    )

    if ast.dump(tree) != ast.dump(ast.parse(formatted)):
        raise ValueError(
            "После форматирования изменилось дерево выражений Python"
        )

    return formatted


def format_file(
        path: Path,
        source: str
) -> str:

    if path.suffix == ".py":
        return format_source(source)

    if path.suffix != ".ipynb":
        raise ValueError(f"Ожидался файл .py или .ipynb: {path}")

    notebook = json.loads(source)
    changed = False

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            if code.lstrip().startswith(("%%", "%", "!")):
                continue

            formatted = format_source(code)
            if not code.endswith("\n"):
                formatted = formatted.rstrip("\n")

            if formatted != code:
                cell["source"] = formatted.splitlines(keepends=True)
                changed = True

    if not changed:
        return source

    return (
        json.dumps(
            notebook,
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )


def main() -> int:

    parser = ArgumentParser(description=__doc__)

    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Проверить без записи",
    )

    args = parser.parse_args()

    paths = args.files or [
        *ROOT.glob("*.py"),
        *ROOT.glob("movie_assistant/**/*.py"),
        *ROOT.glob("scripts/**/*.py"),
        *ROOT.glob("checks/**/*.py"),
        *ROOT.glob("notebooks/*.ipynb"),
    ]

    changes = {}

    for path in sorted(set(paths)):
        try:
            source = path.read_text(encoding="utf-8")

            formatted = format_file(
                path,
                source,
            )
        except (
            OSError,
            ValueError,
            SyntaxError,
            subprocess.CalledProcessError,
        ) as error:
            parser.error(f"{path}: {getattr(error, 'stderr', None) or error}")

        if formatted != source:
            changes[path] = (source, formatted)

    for path, (source, formatted) in changes.items():
        print(path)

        if not args.check:
            if path.read_text(encoding="utf-8") != source:
                parser.error(f"Файл изменился во время проверки: {path}")

            path.write_text(
                formatted,
                encoding="utf-8",
            )

    print(f"Проверено файлов — {len(paths)}, с изменениями — {len(changes)}.")

    return int(args.check and bool(changes))


if __name__ == "__main__":
    raise SystemExit(main())
