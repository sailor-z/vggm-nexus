"""The repository as published: no absolute home, user or scratch paths and no e-mail addresses in any file, every
Python file compiles, the README agrees with the two demo scripts, the package and the saved README.txt, the two
dependency lists agree, and the adapted third-party modules keep their licence headers. CPU only. In a git checkout
the files are those git tracks; elsewhere (an unpacked archive, say) the folder is walked."""
import ast
import importlib
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
LICENCES = ROOT / "third_party_licenses"
VGGT_OMEGA_LICENCE = LICENCES / "LICENSE-VGGT-Omega"

SKIPPED_NAMES = {"__pycache__", "site-packages", "dist-packages"}  # caches and installed packages
SKIPPED_TOP_FOLDERS = {"outputs", "data"}  # the demos' results and the evaluation data
SCRIPTS = ("demo_multiview.py", "demo_4d.py")
EVALUATIONS = ("eval_worldtrack.py", "eval_tapvid3d.py")
SKIPPED_SUFFIXES = {".safetensors", ".pth", ".pyc"}  # weights and bytecode
IMAGES = {".jpg", ".jpeg", ".png"}  # the examples: compressed bytes, not text
# An absolute path below a home, user or scratch folder (/home/<name>/, /Users/<name>/, /scratch/<name>/), any case.
PRIVATE_PATH = re.compile(rb"/(?:home|users|scratch)/[\w.-]+/", re.IGNORECASE)
EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

# Modules adapted from VGGT-Omega (FAIR Noncommercial Research License), and those of them that carry DINOv3 code.
ADAPTED = ("vggm_nexus/backbone/aggregator.py", "vggm_nexus/backbone/layers.py",
           "vggm_nexus/backbone/vision_transformer.py", "vggm_nexus/pyramid.py", "vggm_nexus/camera.py")
DINOV3 = ("vggm_nexus/backbone/layers.py", "vggm_nexus/backbone/vision_transformer.py")
META_COPYRIGHT = "# Copyright (c) Meta Platforms, Inc. and affiliates.\n# All rights reserved.\n"


def repository_files(root=ROOT):
    """The repository's files, as paths relative to root: in a git checkout, the files git tracks; otherwise every file
    below root except in hidden folders (but .github), virtual environments, installed packages, caches and the
    demos' outputs, and except weights and bytecode."""
    if (root / ".git").exists() and shutil.which("git"):
        listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True)
        if listed.returncode == 0:
            names = sorted(name for name in listed.stdout.decode().split("\0") if name)
            return [Path(name) for name in names if (root / name).is_file()]
    files = []
    for folder, folders, names in os.walk(root):
        relative = Path(folder).relative_to(root)
        folders[:] = sorted(name for name in folders if not skipped_folder(Path(folder) / name, relative == Path(".")))
        files += [relative / name for name in sorted(names) if Path(name).suffix not in SKIPPED_SUFFIXES]
    return files


def skipped_folder(path, top):
    """Whether the walk leaves out this folder: hidden (but .github), a virtual or conda environment, installed
    packages, a cache, or the demos' outputs at the top."""
    hidden = path.name.startswith(".") and path.name != ".github"
    environment = (path / "pyvenv.cfg").is_file() or (path / "conda-meta").is_dir()
    return hidden or environment or path.name in SKIPPED_NAMES or (top and path.name in SKIPPED_TOP_FOLDERS)


def leaks(root=ROOT):
    """(file, match) for every absolute home, user or scratch path, and every e-mail address outside the third-party
    licence texts (which may hold their publishers' addresses) and the example images (whose compressed bytes can
    look like one)."""
    found = []
    for path in repository_files(root):
        data = (root / path).read_bytes()
        found += [(str(path), match.decode(errors="replace")) for match in PRIVATE_PATH.findall(data)]
        if path.parts[0] != LICENCES.name and path.suffix.lower() not in IMAGES:
            found += [(str(path), match.decode(errors="replace")) for match in EMAIL.findall(data)]
    return found


def code_blocks(language):
    """The bodies of the README's fenced code blocks of a language ("" for none)."""
    return [body for lang, body in re.findall(r"^```(\w*)\n(.*?)^```", README.read_text(), re.M | re.S)
            if lang == language]


def script_commands():
    """Each `python <script> ...` command of the README's shell code blocks for the demo and evaluation scripts, as
    (script, argument list)."""
    commands = []
    for block in code_blocks("bash"):
        for line in block.replace("\\\n", " ").splitlines():
            tokens = shlex.split(line, comments=True)
            for script in SCRIPTS + EVALUATIONS:
                if script in tokens:
                    commands.append((script, tokens[tokens.index(script) + 1:]))
    return commands


def demo_help(script):
    result = subprocess.run([sys.executable, str(ROOT / script), "--help"], capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr
    return result.stdout


def load_demo(script="demo_multiview.py"):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def requirements():
    lines = (line.split("#")[0].replace(" ", "") for line in (ROOT / "requirements.txt").read_text().splitlines())
    return sorted(line for line in lines if line)


def pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


# No private paths or addresses


def test_no_private_paths_or_email_addresses():
    files = repository_files()
    assert {Path("README.md"), *map(Path, SCRIPTS)} <= set(files)  # the scan sees the repository
    assert not leaks()


def home_path(top):
    """A file path in the folder of a user "someone" below the top folder top (home, Users, scratch), built at run
    time so that this file holds no such path."""
    return "/".join(("", top, "someone", "data"))


def private_part(top):
    """The part of home_path(top) that the scan reports."""
    return home_path(top).removesuffix("data")


ADDRESS = "someone" + "@" + "example.org"


def test_the_scan_finds_planted_leaks(tmp_path):
    """The scan itself, outside a git checkout: it finds absolute home, user and scratch paths (any case) and e-mail
    addresses; it allows the Hugging Face repository name and the licence texts' addresses; it skips hidden folders
    (but .github), virtual environments, site-packages, caches, demo outputs and weights."""
    package = tmp_path / "vggm_nexus"
    package.mkdir()
    (package / "clean.py").write_text('REPOSITORY = "Sailorzc/vggm-nexus"\nx = a @ b.T\ncache = "~/.cache"\n')
    tops = ("home", "Users", "SCRATCH")
    for index, top in enumerate(tops):
        (package / f"leak_{index}.py").write_text(f"path = '{home_path(top)}'\n")
    (tmp_path / "notes.md").write_text(f"Write to {ADDRESS}.\n")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "workflow.yml").write_text(f"to: {ADDRESS}\n")
    (tmp_path / LICENCES.name).mkdir()
    (tmp_path / LICENCES.name / "LICENSE-X").write_text(f"Questions: {ADDRESS}\n")
    leak = f"{home_path('home')} {ADDRESS}\n"
    for skipped in (".git", ".venv", ".idea", ".vscode", ".tooling", "__pycache__", "outputs", "lib/site-packages",
                    "env/lib/python3.12/site-packages/pkg", "conda/pkgs"):
        (tmp_path / skipped).mkdir(parents=True)
        (tmp_path / skipped / "file.txt").write_text(leak)
    (tmp_path / "env" / "pyvenv.cfg").write_text("home = /usr/bin\n")  # a virtual environment
    (tmp_path / "env" / "notes.txt").write_text(leak)
    (tmp_path / "conda" / "conda-meta").mkdir()  # a conda environment
    (tmp_path / "nexus.safetensors").write_text(leak)
    found = leaks(tmp_path)
    expected = [(f"vggm_nexus/leak_{index}.py", private_part(top)) for index, top in enumerate(tops)]
    assert sorted(found) == sorted(expected + [("notes.md", ADDRESS), (".github/workflow.yml", ADDRESS)])


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_in_a_git_checkout_the_scan_reads_the_tracked_files_only(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "tracked.py").write_text(f"path = '{home_path('home')}'\n")
    (tmp_path / "clean.py").write_text("x = 1\n")
    git("add", "tracked.py", "clean.py")
    (tmp_path / "untracked.md").write_text(f"Write to {ADDRESS}.\n")
    (tmp_path / "venv" / "lib").mkdir(parents=True)  # an environment that git does not track
    (tmp_path / "venv" / "lib" / "METADATA").write_text(f"Author-email: {ADDRESS}\n")
    assert repository_files(tmp_path) == [Path("clean.py"), Path("tracked.py")]
    assert leaks(tmp_path) == [("tracked.py", private_part("home"))]


# Python files


def test_lines_are_at_most_120_columns():
    """Every file but the third-party licence texts and the example images, and the README.txt that the demos write,
    keeps its lines within 120 columns."""
    from vggm_nexus.export import readme as saved_readme

    texts = {str(path): (ROOT / path).read_bytes().decode("utf-8", errors="replace")
             for path in repository_files() if path.parts[0] != LICENCES.name and path.suffix.lower() not in IMAGES}
    texts["README.txt"] = saved_readme(64, 384, 688, 12_345_678)
    texts["README.txt, 4D"] = saved_readme(64, 384, 688, None, points=False)
    long = [f"{name}:{number} ({len(line)} columns)" for name, text in texts.items()
            for number, line in enumerate(text.splitlines(), 1) if len(line) > 120]
    assert not long


def test_every_python_file_compiles():
    sources = [path for path in repository_files() if path.suffix == ".py"]
    assert {*map(Path, SCRIPTS), Path("tests/test_repository.py")} <= set(sources)
    for path in sources:
        compile((ROOT / path).read_bytes(), str(path), "exec")


# Third-party licences


def leading_comments(path):
    """The comment lines at the top of a file, blank lines included, up to its first code."""
    lines = []
    for line in path.read_text().splitlines(keepends=True):
        if line.strip() and not line.startswith("#"):
            break
        lines.append(line)
    return "".join(lines)


def test_third_party_licence_texts_exist():
    assert VGGT_OMEGA_LICENCE.read_text().startswith("FAIR Noncommercial Research License\n")


def test_adapted_modules_keep_their_headers():
    for name in ADAPTED:
        header = leading_comments(ROOT / name)
        assert header.startswith(META_COPYRIGHT), name
        assert "Adapted from VGGT-Omega" in header and "third_party_licenses/LICENSE-VGGT-Omega" in header, name
    for name in DINOV3:
        assert "the terms of the DINOv3 License Agreement." in leading_comments(ROOT / name), name


def test_every_module_with_a_meta_header_is_listed():
    """A module with Meta's copyright header is one of the adapted modules that the README names."""
    headed = sorted(str(path) for path in repository_files() if path.suffix == ".py"
                    and leading_comments(ROOT / path).startswith(META_COPYRIGHT))
    assert headed == sorted(ADAPTED)


def test_readme_names_the_third_party_terms():
    readme = README.read_text()
    assert "FAIR Noncommercial Research License" in readme and "third_party_licenses/LICENSE-VGGT-Omega" in readme
    assert "DINOv3 License Agreement" in readme
    for name in ADAPTED:
        assert name in readme, name


# The README against the code


@pytest.mark.parametrize("script", SCRIPTS)
def test_readme_commands_match_demo_help(script):
    """Every option of every README command of a demo script is in its --help, the help's required options are
    given, and the script's own parser accepts the command."""
    help_text = demo_help(script)
    usage, options = help_text.split("\n\n")[0], help_text.split("\noptions:\n")[1]
    known = set(re.findall(r"(?<![\w-])(--?[a-z][a-z-]*)", options))
    required = set(re.findall(r"--[a-z][a-z-]*", re.sub(r"\[[^\]]*\]", "", usage)))
    assert required == {"--input", "--output"}, required
    commands = [argv for name, argv in script_commands() if name == script]
    assert commands, script
    parse_args = load_demo(script).parse_args
    for argv in commands:
        given = {token for token in argv if token.startswith("-")}
        assert given <= known, (argv, given - known)
        if given & {"-h", "--help"}:
            continue
        assert required <= given, argv
        try:
            parse_args(argv)
        except SystemExit:
            pytest.fail(f"{script} does not accept the README command {shlex.join(argv)}")


@pytest.mark.parametrize("script", EVALUATIONS)
def test_readme_evaluates_each_benchmark(script, monkeypatch):
    """The README's command of each evaluation script is accepted and reads the folder that the README downloads the
    benchmark's data to and the checkpoint that it downloads the weights to."""
    module = load_demo(script)
    seen = []
    monkeypatch.setattr(module, "evaluate", lambda args, score_clip: seen.append(args))
    commands = [argv for name, argv in script_commands() if name == script]
    assert len(commands) == 1
    module.main(commands[0])
    blocks = "\n".join(code_blocks("bash"))
    assert str(seen[0].data) in blocks.replace(shlex.join(["python", script, *commands[0]]), "")
    folder, name = seen[0].weights.parts
    assert f"{name} --local-dir {folder}" in blocks


# Packaging


def test_requirements_and_pyproject_declare_the_same_dependencies():
    project = pyproject()["project"]
    assert sorted(dependency.replace(" ", "") for dependency in project["dependencies"]) == requirements()
    assert "torch>=2.13" in requirements()  # no upper bound
    # OpenCV without its GUI part, which needs libGL, missing on many headless GPU machines.
    opencv = [line for line in requirements() if line.startswith("opencv")]
    assert opencv == ["opencv-python-headless>=4.11"], opencv


def test_pyyaml_reads_the_settings_file():
    """The package reads configs/demo.yaml with PyYAML, a declared dependency."""
    assert [line for line in requirements() if line.startswith("pyyaml")] == ["pyyaml>=6.0"]


# Third-party modules that the tests import under another name than their distribution's.
DISTRIBUTIONS = {"PIL": "pillow", "cv2": "opencv-python-headless", "yaml": "pyyaml"}


def test_plain_pytest_finds_the_package_and_the_test_dependencies():
    """From a clone, plain `pytest` imports the package (pyproject.toml puts the repository root on sys.path), and
    every third-party module that the tests import is a dependency or in the `test` extra."""
    config = pyproject()
    options = config["tool"]["pytest"]["ini_options"]
    assert options["pythonpath"] == ["."] and options["testpaths"] == ["tests"]
    declared = {re.match(r"[\w.-]+", requirement).group(0).lower().replace("_", "-") for requirement in
                [*config["project"]["dependencies"], *config["project"]["optional-dependencies"]["test"]]}
    tests = sorted((ROOT / "tests").glob("*.py"))
    imported = set()
    for path in tests:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and not node.level:
                imported.add(node.module.split(".")[0])
    own = {path.stem for path in [*tests, *ROOT.glob("*.py")]} | {"vggm_nexus"}
    third_party = imported - set(sys.stdlib_module_names) - own
    assert {"pytest", "PIL", "torch"} <= third_party
    needed = {DISTRIBUTIONS.get(name, name).lower().replace("_", "-") for name in third_party}
    assert needed <= declared, needed - declared


def test_pyproject_packages_vggm_nexus_and_its_subpackages():
    from setuptools import find_packages

    config = pyproject()
    assert config["project"]["name"] == "vggm-nexus"
    assert not {"scripts", "gui-scripts", "entry-points"} & set(config["project"])  # no console entry point
    include = config["tool"]["setuptools"]["packages"]["find"]["include"]
    packages = {".".join(path.parent.relative_to(ROOT).parts) for path in (ROOT / "vggm_nexus").rglob("__init__.py")
                if "__pycache__" not in path.parts}
    assert set(find_packages(str(ROOT), include=include)) == packages
    assert {"vggm_nexus", "vggm_nexus.backbone", "vggm_nexus.decoder"} <= packages
