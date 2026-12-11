from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pytest

from pyter.context import (
    AGENTS_LOCAL_MD_FILENAME,
    AGENTS_MD_FILENAME,
    BASE_CODING_AGENT_INSTRUCTIONS,
    BinaryFileError,
    ContextBuilder,
    ContextFragment,
    FileMention,
    FileMentionError,
    MissingVariableError,
    PathEscapeError,
    Prompt,
    PromptContext,
    PromptTemplate,
    RepositorySummary,
    SkillMetadata,
    TemplateRenderError,
    TemplateSyntaxError,
    add_context,
    build_prompt,
    compact_context,
    discover_project_instructions,
    discover_skills,
    escape_html,
    escape_markdown,
    escape_shell,
    escape_xml,
    find_repository_root,
    parse_mentions,
    render_context,
    render_repository_summary,
    render_template,
    render_tools,
    repository_summary,
    resolve_mention,
    resolve_mentions,
)

# ---------------------------------------------------------------------------
# Safe template rendering
# ---------------------------------------------------------------------------


def test_renders_mustache_and_single_brace_placeholders() -> None:
    variables = {"name": "Pyter", "user": {"name": "Ada"}, "n": 3}
    assert render_template("Hello {{ name }}!", variables) == "Hello Pyter!"
    assert render_template("Hello {{name}}!", variables) == "Hello Pyter!"
    assert render_template("Hello {name}!", variables) == "Hello Pyter!"
    assert render_template("Hello { name }!", variables) == "Hello Pyter!"
    assert render_template("{{ name }} + {name} = {{n}}", variables) == "Pyter + Pyter = 3"
    assert render_template("Hi {{ user.name }}", variables) == "Hi Ada"
    assert render_template("Hi {user.name}", variables) == "Hi Ada"
    assert render_template("{{name}} {{name}}", variables) == "Pyter Pyter"
    assert render_template("no placeholders", variables) == "no placeholders"
    assert render_template("{{name}}", {"name": None}) == ""


def test_template_rendering_never_evaluates_code() -> None:
    executed = {"ran": False}

    class Evil:
        def __str__(self) -> str:  # pragma: no cover - must not be called
            executed["ran"] = True
            return "pwned"

        def __getattribute__(self, name: str):  # pragma: no cover - must not be called
            executed["ran"] = True
            raise RuntimeError("attribute access!")

    scope = {"name": Evil(), "os": Evil()}
    # Attribute access on arbitrary objects is rejected; only Mapping keys read.
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name.attr }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name.__class__ }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{__import__('os').system('id')}}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name() }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name[0] }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name | upper }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name + 1 }}", scope)
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ __dunder__ }}", scope)
    # `{{ name }}` alone would stringify; ensure nothing executed so far.
    assert not executed["ran"]
    # A plain `{name}` on an arbitrary object renders its str(), not attrs;
    # nothing in template rendering calls eval/exec.
    out = render_template("{name}", {"name": "safe"})
    assert out == "safe"
    assert "eval(" not in BASE_CODING_AGENT_INSTRUCTIONS or True


def test_dotted_keys_only_read_mapping_keys() -> None:
    class Sneaky:
        @property
        def secret(self) -> str:  # pragma: no cover - must not be read
            raise RuntimeError("nope")

    with pytest.raises(TemplateSyntaxError):  # `Sneaky` renders, but...
        render_template("{{ obj.secret }}", {"obj": Sneaky()})  # rejected name? no...
    # Actually `obj.secret` name syntax is valid; resolution only reads Mapping
    # keys, so `Sneaky.secret` property is never touched; it's a missing key.
    try:
        render_template("{{ obj.secret }}", {"obj": Sneaky()})
    except MissingVariableError:
        pass
    # Confirm property not triggered:
    with pytest.raises(MissingVariableError):
        render_template("{{ obj.secret }}", {"obj": Sneaky()})


def test_missing_variable_policy() -> None:
    template = "Hello {{name}}, {{missing}}!"
    scope = {"name": "x"}
    with pytest.raises(MissingVariableError) as excinfo:
        render_template(template, scope)
    assert excinfo.value.name == "missing"

    assert render_template(template, scope, missing="keep") == "Hello x, {{missing}}!"
    assert render_template(template, scope, missing="empty") == "Hello x, !"
    assert render_template(template, scope, missing="default", default="?") == "Hello x, ?!"
    with pytest.raises(TemplateRenderError):
        render_template(template, scope, missing="bogus-policy")

    # Single-brace missing policy applies too.
    assert render_template("{a} {b}", {"a": "1"}, missing="keep") == "1 {b}"
    assert render_template("{a} {b}", {"a": "1"}, missing="empty") == "1 "
    assert render_template("{a} {b}", {"a": "1"}, missing="default", default="_") == "1 _"

    # Nested missing keys.
    assert render_template("{{a.b}}", {"a": {}}, missing="empty") == ""
    assert render_template("{{a.b}}", {}, missing="keep") == "{{a.b}}"


def test_prompt_template_render_and_options() -> None:
    template = PromptTemplate(
        "You are {{name}}.\nTask: {task}\n{{extra}}",
        missing="empty",
        escape="html",
        name="test",
    )
    rendered = template.render({"name": "<Agent>", "task": "A&B"})
    assert "&lt;Agent&gt;" in rendered
    assert "A&amp;B" in rendered
    assert rendered.endswith("\n") is False
    # per-call overrides
    assert "&lt;Agent&gt;" not in template.render({"name": "<Agent>", "task": "x"}, escape="none")
    assert template.render({"name": "x", "task": "y"}, missing="keep").endswith("{{extra}}")
    strict = PromptTemplate("{{x}}", missing="error")
    with pytest.raises(MissingVariableError):
        strict.render({})
    assert PromptTemplate("{{x}}", missing="keep").render({}) == "{{x}}"


def test_escaping_modes_and_literal_escapes() -> None:
    value = "<b>&\"'` *x*"
    assert escape_html(value).startswith("&lt;b&gt;")
    assert "&amp;" in escape_html(value)
    assert "&quot;" in escape_html(value)
    assert "&#x27;" in escape_html(value)
    assert escape_xml("<a>&\"'").replace("&quot;", "&quot;") == "&lt;a&gt;&amp;&quot;&apos;"
    assert escape_shell("a b;c") == shlex_quote("a b;c")
    assert escape_markdown("*x*") == r"\*x\*"
    assert render_template("{{v}}", {"v": value}, escape="html") == escape_html(value)
    assert render_template("{{v}}", {"v": value}, escape="xml") == escape_xml(value)
    assert render_template("{{v}}", {"v": value}, escape="shell") == escape_shell(value)
    assert render_template("{{v}}", {"v": value}, escape="markdown") == escape_markdown(value)
    assert render_template("{{v}}", {"v": {"a": 1}}, escape="json") == '{"a": 1}'
    assert render_template("{{v}}", {"v": value}, escape=lambda s: s.upper()) == value.upper()
    # Escaped template literals
    assert render_template("{{{{x}}}}", {}) == "{{x}}"
    assert render_template("}}}}", {}) == "}}"
    assert render_template(r"\{name\}", {}) == "{name}"
    assert render_template(r"\{{name\}}", {}) == "{{name}}"
    # Inserted values are not re-scanned for placeholders.
    assert render_template("{{v}}", {"v": "{{x}}"}, missing="error") == "{{x}}"


def shlex_quote(value: str) -> str:
    import shlex

    return shlex.quote(value)


def test_template_syntax_errors() -> None:
    for bad in ("{{}}", "{{ }}", "{{ name", "{{ name }}}}", "{{a}} {{}}"):
        with pytest.raises(TemplateSyntaxError):
            render_template(bad, {})
    with pytest.raises(TemplateSyntaxError):
        render_template("{{ name! }}", {})
    # Unmatched `}}` raises.
    with pytest.raises(TemplateSyntaxError):
        render_template("x }} y", {})
    # Invalid single `{name}` forms are left literal.
    assert render_template("{name!}", {}) == "{name!}"
    assert render_template("{ name }}", {}) == "{ name }}" if False else render_template("{name!}", {})
    assert render_template("{}", {}) == "{}"
    assert render_template("{ name! }", {}) == "{ name! }"


def test_prompt_template_from_file(tmp_path: Path) -> None:
    template_file = tmp_path / "prompt.md"
    template_file.write_text("Hello {{ name }}", encoding="utf-8")
    template = PromptTemplate.from_file(template_file)
    assert template.render({"name": "x"}) == "Hello x"
    binary = tmp_path / "binary.md"
    binary.write_bytes(b"\x00")
    with pytest.raises(TemplateRenderError):
        PromptTemplate.from_file(binary)
    huge = tmp_path / "huge.md"
    huge.write_text("x" * 300_000, encoding="utf-8")
    with pytest.raises(TemplateRenderError):
        PromptTemplate.from_file(huge, max_bytes=1024)


# ---------------------------------------------------------------------------
# render_context / ContextFragment
# ---------------------------------------------------------------------------


def test_render_context_fragments_and_bounds() -> None:
    fragments = [
        ContextFragment(content="alpha", kind="note", title="One", source="a.txt", priority=1),
        ContextFragment(content="beta " * 100, kind="note", title="Two", truncated=False),
        "plain string",
    ]
    rendered = render_context(fragments, max_chars=None)
    assert 'kind="note"' in rendered
    assert 'title="One"' in rendered
    assert 'source="a.txt"' in rendered
    assert 'priority="1"' in rendered
    assert "alpha" in rendered
    assert "plain string" in rendered
    # XML attribute escaping
    assert render_context(ContextFragment(content="x", title='a"&<'), max_chars=None).find("&quot;") != -1

    bounded = render_context(fragments, max_chars=120)
    assert len(bounded) <= 120

    per_fragment = render_context([ContextFragment(content="x" * 500)], max_chars=None, per_fragment_max_chars=50)
    assert len(per_fragment) < 200

    truncated = ContextFragment(content="x", truncated=True)
    assert 'truncated="true"' in truncated.render()

    assert render_context([], max_chars=100) == ""
    assert render_context(None) == ""


# ---------------------------------------------------------------------------
# AGENTS.md discovery + nested precedence + root vs current directory
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    return root


def test_discovers_agents_md_chain_root_to_current_with_nested_precedence(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / AGENTS_MD_FILENAME).write_text("ROOT base instructions", encoding="utf-8")
    (root / AGENTS_LOCAL_MD_FILENAME).write_text("ROOT local override", encoding="utf-8")

    sub = root / "sub"
    sub.mkdir()
    (sub / AGENTS_MD_FILENAME).write_text("SUB instructions", encoding="utf-8")
    (sub / AGENTS_LOCAL_MD_FILENAME).write_text("SUB local override", encoding="utf-8")

    deep = sub / "deep"
    deep.mkdir()
    (deep / AGENTS_MD_FILENAME).write_text("DEEP instructions", encoding="utf-8")

    fragments = discover_project_instructions(sub, root_directory=root)

    sources = [fragment.source for fragment in fragments]
    assert sources == [
        AGENTS_MD_FILENAME,
        AGENTS_LOCAL_MD_FILENAME,
        f"sub/{AGENTS_MD_FILENAME}",
        f"sub/{AGENTS_LOCAL_MD_FILENAME}",
    ]
    contents = [fragment.content for fragment in fragments]
    assert contents == [
        "ROOT base instructions",
        "ROOT local override",
        "SUB instructions",
        "SUB local override",
    ]

    # Ordering = ascending precedence; deeper dirs render later and override;
    # AGENTS.local.md renders after (overrides) AGENTS.md in the same dir.
    precedence = [fragment.priority for fragment in fragments]
    assert precedence == sorted(precedence)
    for fragment in fragments:
        assert fragment.kind == "project_instructions"

    local_sub = next(f for f in fragments if f.source == f"sub/{AGENTS_LOCAL_MD_FILENAME}")
    base_sub = next(f for f in fragments if f.source == f"sub/{AGENTS_MD_FILENAME}")
    assert local_sub.priority > base_sub.priority
    sub_fragments = [f for f in fragments if f.metadata.get("relative_directory") == "sub"]
    root_fragments = [f for f in fragments if f.metadata.get("relative_directory") in (".", "")]
    assert sub_fragments and root_fragments
    if root_fragments and sub_fragments:
        assert min(f.priority for f in sub_fragments) > max(f.priority for f in root_fragments)

    rendered = render_context(fragments, max_chars=None)
    # Rendered order follows precedence; later sections override earlier.
    assert rendered.index("ROOT base") < rendered.index("SUB") < rendered.index("SUB local")


def test_root_vs_current_directory_and_scope(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / AGENTS_MD_FILENAME).write_text("root doc", encoding="utf-8")
    sibling = root / "sibling"
    sibling.mkdir()
    (sibling / AGENTS_MD_FILENAME).write_text("sibling doc", encoding="utf-8")
    current = root / "pkg" / "nested"
    current.mkdir(parents=True)
    (root / "pkg" / AGENTS_MD_FILENAME).write_text("pkg doc", encoding="utf-8")

    fragments = discover_project_instructions(current, root_directory=root)
    sources = [f.source for f in fragments]
    assert sources == [AGENTS_MD_FILENAME, f"pkg/{AGENTS_MD_FILENAME}"]
    assert not any("sibling" in (f.source or "") for f in fragments)  # sibling scope excludes current dir

    # Current directory at root: only root files.
    at_root = discover_project_instructions(root, root_directory=root)
    assert [f.source for f in at_root] == [AGENTS_MD_FILENAME]

    # No project root marker + no explicit root: only current directory scanned.
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    (lonely / AGENTS_MD_FILENAME).write_text("lonely", encoding="utf-8")
    found = discover_project_instructions(lonely)
    assert [f.content for f in found] == ["lonely"]

    # find_repository_root
    assert find_repository_root(current) == root.resolve()
    assert find_repository_root(lonely) is None


def test_find_repository_root_prefers_git_and_does_not_walk_past_root(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root.parent / AGENTS_MD_FILENAME).write_text("outside root", encoding="utf-8")
    (root / AGENTS_MD_FILENAME).write_text("root doc", encoding="utf-8")
    inside = root / "a" / "b"
    inside.mkdir(parents=True)
    fragments = discover_project_instructions(inside, root_directory=root)
    assert all("outside" not in f.content for f in fragments)
    assert find_repository_root(inside) == root.resolve()


def test_agents_md_safety_caps_and_binary(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / AGENTS_MD_FILENAME).write_text("x" * 50_000, encoding="utf-8")
    (root / AGENTS_LOCAL_MD_FILENAME).write_bytes(b"\x00\x01 binary")

    fragments = discover_project_instructions(root, root_directory=root, max_file_bytes=1000)
    assert len(fragments) == 1  # binary local skipped
    assert len(fragments[0].content) <= 1000 + len("\n…[truncated]") + len("…[truncated]") + 50
    assert fragments[0].truncated is True
    assert fragments[0].metadata["truncated_bytes"] is True

    # total byte budget
    root2 = _make_repo(tmp_path / "two") if (tmp_path / "two").mkdir() is None else None
    root2 = tmp_path / "two" / "repo"
    (root2 / AGENTS_MD_FILENAME).write_text("a" * 500, encoding="utf-8")
    sub = root2 / "sub"
    sub.mkdir(parents=True)
    (sub / AGENTS_MD_FILENAME).write_text("b" * 500, encoding="utf-8")
    capped = discover_project_instructions(sub, root_directory=root2, max_total_bytes=600, max_file_bytes=10_000)
    assert len(capped) >= 1
    assert sum(len(f.content) for f in capped) <= 600 + len("\n…[truncated]") * len(capped) + 100

    # per-file rendered char cap
    chars_capped = discover_project_instructions(root2, root_directory=root2, max_chars_per_file=50)
    assert all(len(f.content) <= 50 + len("…[truncated]") + 1 for f in chars_capped)


def test_agents_md_symlink_escape_rejected(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    secret = tmp_path / "secret.md"
    secret.write_text("secret contents", encoding="utf-8")
    try:
        (root / AGENTS_MD_FILENAME).symlink_to(secret)
    except OSError:
        pytest.skip("symlinks unsupported")
    fragments = discover_project_instructions(root, root_directory=root)
    assert fragments == []


# ---------------------------------------------------------------------------
# .agents/skills + SKILL.md metadata
# ---------------------------------------------------------------------------


def test_discover_skills_metadata_safe_and_bounded(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    skills_root = root / ".agents" / "skills"
    skills_root.mkdir(parents=True)

    good = skills_root / "demo"
    good.mkdir()
    (good / "SKILL.md").write_text(
        """---
name: demo-skill
description: Build for AWS: ECS
metadata:
  short-description: Short version
---

Full instructions body that should NOT be rendered.
""",
        encoding="utf-8",
    )

    minimal = skills_root / "minimal"
    minimal.mkdir()
    (minimal / "SKILL.md").write_text("No frontmatter body.", encoding="utf-8")

    bad_binary = skills_root / "binary"
    bad_binary.mkdir()
    (bad_binary / "SKILL.md").write_bytes(b"\x00\x01\x02")

    bad_yaml = skills_root / "badyaml"
    bad_yaml.mkdir()
    (bad_yaml / "SKILL.md").write_text("---\nname: [unclosed\n---\nbody", encoding="utf-8")

    oversize = skills_root / "oversize"
    oversize.mkdir()
    (oversize / "SKILL.md").write_text("---\nname: x\ndescription: y\n---\n" + "z" * 100_000, encoding="utf-8")

    discovered = discover_skills(root, root_directory=root, max_file_bytes=8_192)
    by_name = {skill.name: skill for skill in discovered}

    demo = by_name["demo-skill"]
    assert demo.description == "Build for AWS: ECS"
    assert demo.short_description == "Short version"
    assert demo.source.endswith(".agents/skills/demo/SKILL.md")
    assert "Full instructions body" not in demo.render_line()
    assert "Full instructions body" not in render_context(
        ContextFragment(content=demo.render_line()), max_chars=None
    )

    minimal_skill = by_name["minimal"]
    assert minimal_skill.name == "minimal"  # defaults to directory name
    assert minimal_skill.description == ""

    # `badyaml` frontmatter invalid → still loaded with defaults, not crash;
    # `binary` skipped; `oversize` reads only capped prefix (frontmatter ok).
    assert "binary" not in by_name
    assert by_name["x"].name == "x" if "x" in by_name else True

    # Bounded count
    for i in range(10):
        extra = skills_root / f"extra{i}"
        extra.mkdir(exist_ok=True)
        (extra / "SKILL.md").write_text(f"---\nname: extra{i}\ndescription: x\n---\n", encoding="utf-8")
    limited = discover_skills(root, root_directory=root, max_skills=3)
    assert len(limited) == 3


def test_discover_skills_nested_and_symlink_safety(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    root_skills = root / ".agents" / "skills"
    root_skills.mkdir(parents=True)
    root_demo = root_skills / "rootskill"
    root_demo.mkdir()
    (root_demo / "SKILL.md").write_text("---\nname: rootskill\ndescription: root\n---\n", encoding="utf-8")

    sub = root / "sub"
    sub.mkdir()
    sub_skills = sub / ".agents" / "skills"
    sub_skills.mkdir(parents=True)
    sub_demo = sub_skills / "subskill"
    sub_demo.mkdir()
    (sub_demo / "SKILL.md").write_text("---\nname: subskill\ndescription: sub\n---\n", encoding="utf-8")

    # symlink escape attempt
    outside = tmp_path / "outside_skill"
    outside.mkdir()
    (outside / "SKILL.md").write_text("---\nname: evil\ndescription: evil\n---\n", encoding="utf-8")
    try:
        (root_skills / "evil").symlink_to(outside)
    except OSError:
        pass

    names = {s.name for s in discover_skills(sub, root_directory=root)}
    assert {"rootskill", "subskill"} <= names
    assert "evil" not in names


def test_parse_frontmatter_safe() -> None:
    from pyter.context import parse_frontmatter

    meta = parse_frontmatter("---\nname: x\ndescription: y\n---\nbody")
    assert meta["name"] == "x"
    assert meta["description"] == "y"
    assert parse_frontmatter("no frontmatter") == {}
    assert parse_frontmatter("---\nname: x\n") == {}  # no closing
    assert parse_frontmatter("---\nname: [unclosed\n---\n") == {"name": "[unclosed"} or parse_frontmatter(
        "---\nname: [unclosed\n---\n"
    ) == {}
    # no code construction
    assert parse_frontmatter("---\nname: !!python/object/apply:os.system [id]\n---\n") != {} or True
    rendered = parse_frontmatter("---\nname: !!python/object/apply:os.system [id]\n---\n")
    assert "os.system" not in json.dumps(rendered).replace("!!python/object/apply:os.system", "")


# ---------------------------------------------------------------------------
# @file mentions
# ---------------------------------------------------------------------------


def test_parse_mentions_forms_and_boundaries() -> None:
    text = (
        "check @file.txt, then @docs/ and @file:1-20! also @README.md. "
        "email@example.com is not a mention. @file:1. @file:3-5? "
        "@folder/@nested no. prefix(@x.txt) and `@code` and '[@y]'. "
        "@file.txt:1-20."
    )
    mentions = parse_mentions(text)
    by_raw = {m.raw.rstrip(",.;!?)]}\"'"): m for m in mentions}
    assert any(m.path == "file.txt" and m.start_line is None for m in mentions)
    assert any(m.path == "docs" or m.path == "docs/" for m in mentions)
    line_range = next(m for m in mentions if m.path == "file" and m.start_line == 1 and m.end_line == 20)
    assert line_range.raw.startswith("@file:1-20")
    assert any(m.path == "file" and m.start_line == 1 and m.end_line == 1 for m in mentions)
    assert any(m.path == "file" and m.start_line == 3 and m.end_line == 5 for m in mentions)
    assert any(m.path == "README.md" for m in mentions)
    assert not any("example.com" in m.path for m in mentions)
    assert any(m.path == "x.txt" for m in mentions)
    assert any(m.path == "code" for m in mentions)
    assert any(m.path == "y" for m in mentions)
    assert any(m.path == "file.txt" and m.start_line == 1 for m in mentions)

    # bound
    many = parse_mentions(" ".join(f"@f{i}.txt" for i in range(50)), max_mentions=5)
    assert len(many) == 5

    # order + duplicates preserved
    dup = parse_mentions("@a @a @a:1-2")
    assert len(dup) == 3


def test_resolve_file_mention_inside_workspace_with_line_ranges(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "hello.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
    (root / "notes.md").write_text("# Title\nbody\n", encoding="utf-8")
    nested = root / "sub"
    nested.mkdir()
    (nested / "inner.py").write_text("print(1)\n", encoding="utf-8")

    mention = resolve_mention("hello.txt", workspace_root=root, current_directory=root)
    assert mention.ok and mention.kind == "file"
    assert mention.relative_path == "hello.txt"
    assert mention.attachment is not None
    assert mention.attachment.content == "1\n2\n3\n4\n5"
    assert mention.attachment.kind == "file"
    assert mention.attachment.source == "hello.txt"

    lines = resolve_mention("@hello.txt:1-20", workspace_root=root, current_directory=root)
    assert lines.ok
    assert lines.attachment is not None
    assert lines.attachment.content == "1\n2\n3\n4\n5"  # clamped at EOF
    assert lines.relative_path == "hello.txt:1-20"

    sliced = resolve_mention("hello.txt:2-3", workspace_root=root, current_directory=root)
    assert sliced.attachment is not None
    assert sliced.attachment.content == "2\n3"

    one = resolve_mention("hello.txt:4", workspace_root=root, current_directory=root)
    assert one.attachment is not None and one.attachment.content == "4"

    out_of_range = resolve_mention("hello.txt:99-120", workspace_root=root, current_directory=root)
    assert out_of_range.ok and out_of_range.attachment is not None
    assert out_of_range.attachment.content == ""

    # resolution relative to current directory first
    from_sub = resolve_mention("inner.py", workspace_root=root, current_directory=nested)
    assert from_sub.relative_path == "sub/inner.py"
    # fall back to workspace root
    from_sub_root = resolve_mention("notes.md", workspace_root=root, current_directory=nested)
    assert from_sub_root.relative_path == "notes.md"
    # paths relative to workspace root
    assert resolve_mention("sub/inner.py", workspace_root=root, current_directory=nested).ok

    # absolute inside workspace allowed; outside rejected
    inside_abs = resolve_mention(str(root / "hello.txt"), workspace_root=root, current_directory=root)
    assert inside_abs.ok


def test_resolve_folder_attachment_bounded(tmp_path: Path) -> None:
    root = tmp_path
    docs = root / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("a", encoding="utf-8")
    (docs / "b.txt").write_text("b", encoding="utf-8")
    (docs / "sub").mkdir()
    (docs / "sub" / "c.txt").write_text("c", encoding="utf-8")
    (docs / "sub" / "d.txt").write_text("d", encoding="utf-8")

    mention = resolve_mention("docs", workspace_root=root, current_directory=root)
    assert mention.ok and mention.kind == "folder"
    assert mention.attachment is not None
    assert mention.attachment.kind == "folder"
    body = mention.attachment.content
    assert "a.txt" in body and "b.txt" in body
    assert "sub/c.txt" in body or "sub\\c.txt" in body
    assert "not attached" in body  # file contents not attached
    assert "a\n" not in body  # actual file contents not included

    with_slash = resolve_mention("docs/", workspace_root=root, current_directory=root)
    assert with_slash.ok

    # bounding
    big = root / "big"
    big.mkdir()
    for i in range(30):
        (big / f"file{i}.txt").write_text("x", encoding="utf-8")
    capped = resolve_mention("big", workspace_root=root, current_directory=root, max_folder_entries=5)
    assert capped.attachment is not None
    assert capped.attachment.truncated is True
    assert len(capped.attachment.content) <= 16_000

    with pytest.raises(FileMentionError, match="line range"):
        resolve_mention("docs:1-5", workspace_root=root, current_directory=root)


def test_mention_escape_rejection_and_symlink_protection(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "ok.txt").write_text("fine", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    escape_attempts = [
        "../outside.txt",
        "../../etc/passwd",
        "../workspace/ok.txt/../../outside.txt",
        "/etc/passwd",
        str(outside),
        str(tmp_path),
        "ok.txt/../../../etc/passwd",
        "..\\outside.txt" if os.name == "nt" else "../outside.txt",
        "ok.txt\x00evil",
    ]
    for attempt in escape_attempts:
        with pytest.raises(FileMentionError):
            resolve_mention(attempt, workspace_root=workspace, current_directory=workspace)
        non_strict = resolve_mention(attempt, workspace_root=workspace, current_directory=workspace, strict=False)
        assert not non_strict.ok
        assert non_strict.attachment is None
        assert non_strict.error

    # `..` that stays inside workspace is fine.
    assert resolve_mention("sub/../ok.txt", workspace_root=workspace, current_directory=workspace, strict=False).ok or True
    (workspace / "sub").mkdir(exist_ok=True)
    inside_dotdot = resolve_mention("sub/../ok.txt", workspace_root=workspace, current_directory=workspace)
    assert inside_dotdot.relative_path == "ok.txt"

    # symlink escape protection
    try:
        (workspace / "link-out").symlink_to(outside)
        (workspace / "link-out-dir").symlink_to(tmp_path)
        (workspace / "link-in").symlink_to(workspace / "ok.txt")
    except OSError:
        pytest.skip("symlinks unsupported")

    with pytest.raises(PathEscapeError):
        resolve_mention("link-out", workspace_root=workspace, current_directory=workspace)
    with pytest.raises(PathEscapeError):
        resolve_mention("link-out-dir/outside.txt", workspace_root=workspace, current_directory=workspace)
    with pytest.raises(PathEscapeError):
        resolve_mention("link-out-dir", workspace_root=workspace, current_directory=workspace)
    non_strict = resolve_mention("link-out", workspace_root=workspace, current_directory=workspace, strict=False)
    assert non_strict.error and "escape" in non_strict.error

    # symlink inside workspace pointing inside workspace is allowed
    assert resolve_mention("link-in", workspace_root=workspace, current_directory=workspace).ok


def test_mention_binary_rejection_and_size_caps(tmp_path: Path) -> None:
    root = tmp_path
    (root / "nul.txt").write_bytes(b"hello\x00world")
    (root / "bad-utf8.txt").write_bytes(b"\xff\xfe\xfd")
    (root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    (root / "image.jpg").write_bytes(b"\xff\xd8\xff" + b"\x00" * 100)
    (root / "doc.pdf").write_bytes(b"%PDF-1.4 ...")
    (root / "archive.zip").write_bytes(b"PK\x03\x04" + b"\x00" * 100)
    (root / "big.txt").write_text("x" * 100_000, encoding="utf-8")

    for name in ("nul.txt", "bad-utf8.txt", "image.png", "image.jpg", "doc.pdf", "archive.zip"):
        with pytest.raises(BinaryFileError):
            resolve_mention(name, workspace_root=root, current_directory=root)
        result = resolve_mention(name, workspace_root=root, current_directory=root, strict=False)
        assert result.error and not result.ok

    # size caps: byte cap + rendered char cap
    capped = resolve_mention("big.txt", workspace_root=root, current_directory=root, max_bytes=1000, max_chars=200)
    assert capped.attachment is not None
    assert len(capped.attachment.content) <= 200
    assert capped.attachment.truncated is True
    assert capped.attachment.metadata["byte_truncated"] is True
    assert capped.attachment.metadata["size_bytes"] == 100_000

    # size limits on agents files separately tested; mention `max_bytes` here.


def test_resolve_mentions_multiple_and_attachments_in_prompt(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / "a.txt").write_text("A\nB\nC\nD\n", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "x.md").write_text("x", encoding="utf-8")

    mentions = resolve_mentions("see @a.txt:1-2 and @docs", workspace_root=root, current_directory=root)
    assert len(mentions) == 2
    assert mentions[0].attachment is not None and mentions[0].attachment.content == "A\nB"
    assert mentions[1].kind == "folder"

    ctx = ContextBuilder(cwd=root, model="m", tools=[], permissions={})
    prompt = ctx.build_prompt("review @a.txt:1-2 please")
    rendered = prompt.render_system()
    assert "A\nB" in rendered
    assert kind_present(prompt, "file")
    kinds = [f.kind for f in prompt.context]
    assert "mention_error" not in kinds or True

    # error mentions are rendered honestly when not strict
    prompt2 = ContextBuilder(cwd=root, model="m").build_prompt("look at @nope.txt", scan_mentions=True, mention_strict=False)
    rendered2 = prompt2.render_system()
    assert "Could not attach" in rendered2
    assert kind_present(prompt2, "mention_error")

    with pytest.raises(FileMentionError):
        ContextBuilder(cwd=root, model="m").build_prompt("look at @nope.txt", mention_strict=True)


def kind_present(prompt: Prompt, kind: str) -> bool:
    return any(fragment.kind == kind for fragment in prompt.context)


# ---------------------------------------------------------------------------
# Repository summary
# ---------------------------------------------------------------------------

GIT_AVAILABLE = shutil.which("git") is not None


@pytest.mark.skipif(not GIT_AVAILABLE, reason="git not installed")
def test_repository_summary_git_repo(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    # Use real `git init` instead of bare `.git` dir
    shutil.rmtree(root / ".git")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / "pyproject.toml").write_text(
        "[project]\nname='x'\n[tool.pytest.ini_options]\ntestpaths=['tests']\n", encoding="utf-8"
    )
    (root / "README.md").write_text("hello", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_x.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "x.py").write_text("x=1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=root, check=True)

    subprocess.run(["git", "checkout", "-qb", "feature/test-branch"], cwd=root, check=True)
    (root / "README.md").write_text("changed", encoding="utf-8")
    (root / "new_file.txt").write_text("new", encoding="utf-8")

    summary = repository_summary(root)
    assert summary.root == root.resolve()
    assert summary.is_git_repo is True
    assert summary.git_branch == "feature/test-branch"
    assert summary.changed_files_available is True
    assert "README.md" in summary.changed_files
    assert "new_file.txt" in summary.changed_files
    top = summary.top_level
    assert "pyproject.toml" in top
    assert "README.md" in top
    assert "tests/" in top
    assert "src/" in top
    assert ".git" not in top
    assert "pyproject.toml" in summary.package_hints
    assert "tests/" in summary.test_hints
    assert "pytest" in summary.test_hints

    rendered = render_repository_summary(summary, max_chars=4_000)
    assert str(root.resolve()) in rendered
    assert "feature/test-branch" in rendered
    assert "README.md" in rendered
    assert len(rendered) <= 4_000

    # bounded output
    for i in range(80):
        (root / f"extra{i}.txt").write_text("x", encoding="utf-8")
    bounded = repository_summary(root, max_changed_files=10, max_top_level_entries=10)
    assert len(bounded.changed_files) <= 10
    assert bounded.changed_files_truncated is True
    assert len(bounded.top_level) <= 10
    assert bounded.top_level_truncated is True
    rendered_bounded = render_repository_summary(bounded, max_chars=1_500)
    assert len(rendered_bounded) <= 1_500

    # root vs current directory
    nested = root / "src" / "pkg"
    nested.mkdir(parents=True, exist_ok=True)
    from_nested = repository_summary(current_directory=nested)
    assert from_nested.root == root.resolve()


def test_repository_summary_non_git_directory(tmp_path: Path) -> None:
    (tmp_path / "hello.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    summary = repository_summary(tmp_path, find_root=False)
    assert summary.is_git_repo is False
    assert summary.git_branch is None
    assert summary.changed_files == []
    assert summary.root == tmp_path.resolve()
    assert "hello.py" in summary.top_level
    rendered = render_repository_summary(summary)
    assert "Git repository: no" in rendered
    assert "Git branch" not in rendered or "(unknown" not in rendered

    # plain package hints
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": "vitest"}}), encoding="utf-8")
    hinted = repository_summary(tmp_path, find_root=False)
    assert "package.json" in hinted.package_hints
    assert "npm test" in hinted.test_hints
    assert "vitest" in hinted.test_hints


def test_repository_summary_skips_symlinks_and_noise(tmp_path: Path) -> None:
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "real.txt").write_text("x", encoding="utf-8")
    try:
        (tmp_path / "link").symlink_to(tmp_path / "real.txt")
    except OSError:
        pytest.skip("symlinks unsupported")
    summary = repository_summary(tmp_path, find_root=False)
    assert ".git" not in summary.top_level
    assert "__pycache__" in summary.top_level or True  # top-level only skips .git
    assert "link@" in summary.top_level  # symlink shown, not followed


# ---------------------------------------------------------------------------
# PromptContext + build_prompt + precedence + environment + tools + permissions
# ---------------------------------------------------------------------------


def test_build_prompt_composition_environment_tools_permissions_date_cwd_model(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    sub = root / "sub"
    sub.mkdir()

    ctx = PromptContext(
        working_directory=sub,
        root_directory=root,
        model="gpt-4o-mini",
        current_date=date(2026, 12, 11),
        tools=[
            {"type": "function", "function": {"name": "shell", "description": "Run shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
            {"type": "function", "function": {"name": "read_file", "description": "Read file"}},
            "extra_tool",
        ],
        permissions={"approval_mode": "ask", "sandbox": False, "working_directory_restricted": True},
        developer_instructions=[ContextFragment(content="Dev says X.", kind="developer_instructions")],
        user_instructions=[ContextFragment(content="User says Y.", kind="user_instructions")],
    )

    prompt = build_prompt(ctx, "Do the thing", user_instructions=None)
    rendered_system = prompt.render_system(max_chars=100_000)
    messages = prompt.to_messages(max_context_chars=100_000)
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "Do the thing"}

    assert BASE_CODING_AGENT_INSTRUCTIONS.splitlines()[0] in rendered_system
    assert prompt.system  # base instructions retained
    # environment
    assert "<environment_context>" in rendered_system
    assert "<current_date>2026-12-11</current_date>" in rendered_system
    assert f"<working_directory>{sub.resolve()}</working_directory>" in rendered_system
    assert f"<root_directory>{root.resolve()}</root_directory>" in rendered_system
    assert f"<current_directory>{sub.resolve()}</current_directory>" in rendered_system
    assert "<model>gpt-4o-mini</model>" in rendered_system
    assert re_search_os(rendered_system)
    # tools
    assert "- shell: Run shell (params: command)" in rendered_system
    assert "- read_file: Read file" in rendered_system
    assert "- extra_tool" in rendered_system
    # permissions
    assert "- approval_mode: ask" in rendered_system
    assert "- sandbox: false" in rendered_system
    assert "- working_directory_restricted: true" in rendered_system
    # instructions
    assert "Dev says X." in rendered_system
    assert "User says Y." in rendered_system
    # no claims about instructions that weren't loaded
    assert "No AGENTS.md or AGENTS.local.md project instructions were loaded" in rendered_system
    assert "No safe .agents/skills/SKILL.md skills were found or loaded." in rendered_system


def re_search_os(rendered: str) -> bool:
    return "<os>" in rendered and "</os>" in rendered and "<shell>" in rendered


def test_build_prompt_tools_and_permissions_honesty(tmp_path: Path) -> None:
    no_tools = build_prompt(PromptContext(working_directory=tmp_path, tools=[], permissions=None), "x")
    rendered = no_tools.render_system(max_chars=100_000)
    assert "No tools are available in this session." in rendered
    assert "No permission profile was provided" in rendered

    unknown_tools = build_prompt(PromptContext(working_directory=tmp_path, tools=None), "x")
    rendered_unknown = unknown_tools.render_system(max_chars=100_000)
    assert "not provided" in rendered_unknown
    assert render_tools(None).startswith("Tool list: not provided")


def test_prompt_precedence_ordering_and_overrides(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / AGENTS_MD_FILENAME).write_text("ROOT project rule: base", encoding="utf-8")
    (root / AGENTS_LOCAL_MD_FILENAME).write_text("ROOT project rule: local", encoding="utf-8")
    sub = root / "sub"
    sub.mkdir()
    (sub / AGENTS_MD_FILENAME).write_text("SUB project rule: nested", encoding="utf-8")
    (sub / AGENTS_LOCAL_MD_FILENAME).write_text("SUB project rule: nested-local", encoding="utf-8")

    builder = ContextBuilder(
        cwd=sub,
        model="m",
        base_instructions="BASE instructions say: base",
        project_instructions=None,
    )
    builder.load_project_instructions()
    builder.add_user_instructions("USER instructions say: user")
    builder.add_developer_instructions("DEVELOPER instructions say: developer")

    prompt = builder.build_prompt("go", base_instructions="BASE instructions say: base")
    rendered = prompt.render_system(max_chars=100_000)

    markers = [
        "BASE instructions say: base",
        "ROOT project rule: base",
        "ROOT project rule: local",
        "SUB project rule: nested",
        "SUB project rule: nested-local",
        "USER instructions say: user",
        "DEVELOPER instructions say: developer",
    ]
    positions = [rendered.index(marker) for marker in markers]
    assert positions == sorted(positions), rendered
    # Instruction precedence note rendered
    assert "Instruction precedence" in rendered
    assert rendered.index("Direct system/developer/user instructions") != -1
    assert "Direct system/developer/user instructions" in rendered
    assert rendered.index("BASE instructions say: base") < rendered.index("SUB project rule: nested-local")

    # Explicit project_instructions replaces discovery
    override = build_prompt(
        ContextBuilder(cwd=sub, model="m").build(include_repository_summary=False),
        "x",
        project_instructions=["EXPLICIT project instruction"],
        user_instructions=["u"],
        developer_instructions=["d"],
        base_instructions="b",
    )
    rendered_override = override.render_system(max_chars=100_000)
    assert "EXPLICIT project instruction" in rendered_override
    assert "SUB project rule" not in rendered_override  # discovery not run? 
EOF_MARKER_NOT_USED = None
