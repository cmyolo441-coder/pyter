from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Mapping

import pytest

from pyter.subagents import (
    NO_SHARED_MODIFICATIONS,
    RESULT_FIELDS,
    SubagentConfig,
    SubagentManager,
    SubagentResult,
    SubagentState,
    SubagentTask,
    SubagentRole,
    detect_conflicts,
    list_roles,
    merge_results,
    partition_paths,
    partition_workspace,
    partitioned_tasks,
    recommend_changed_approach,
    role_system_prompt,
    run_8_parallel,
)


REQUIRED_RESULT_FIELDS = {
    "summary",
    "files_read",
    "files_changed",
    "commands_run",
    "tests",
    "findings",
    "blockers",
    "confidence",
    "artifacts",
}


def result(summary: str = "ok", **kwargs: Any) -> SubagentResult:
    return SubagentResult(summary=summary, confidence=1.0, **kwargs)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_roles_system_prompts_permissions_tool_allowlists_and_no_shared_modifications() -> None:
    roles = list_roles()
    assert {role.name for role in roles} == {
        "explore",
        "general",
        "code-review",
        "test",
        "docs",
        "research",
        "security",
        "performance",
    }
    assert len(roles) == 8
    for role in roles:
        assert isinstance(role, SubagentRole)
        assert role.system_prompt.strip()
        assert isinstance(role.read_only, bool)
        assert isinstance(role.tool_allowlist, tuple)
        assert role.tool_allowlist
        rendered = role_system_prompt(role, workspace_partition=["owned/file.py"])
        assert NO_SHARED_MODIFICATIONS in rendered
        assert "Tool allowlist" in rendered
        assert role.permission_mode.value in {"read-only", "mutating"}
        if role.read_only:
            assert not (set(role.tool_allowlist) & {"write_file", "replace_in_file", "shell"})
        else:
            assert role.can_mutate

    read_only = {role.name for role in roles if role.read_only}
    mutating = {role.name for role in roles if not role.read_only}
    assert read_only
    assert mutating
    assert {"explore", "code-review", "research", "security"} <= read_only
    assert {"general", "test", "docs", "performance"} <= mutating


def test_result_schema_and_normalization() -> None:
    item = SubagentResult(
        summary="done",
        files_read=["a"],
        files_changed=["b"],
        commands_run=["pytest"],
        tests=["pytest passed"],
        findings=["finding"],
        blockers=[],
        confidence=1.4,
        artifacts=["artifact.txt"],
    )
    assert REQUIRED_RESULT_FIELDS <= set(RESULT_FIELDS)
    assert REQUIRED_RESULT_FIELDS <= set(item.to_dict())
    assert item.confidence == 1.0
    assert item.state == SubagentState.COMPLETED
    mapping = {field: [] for field in REQUIRED_RESULT_FIELDS}
    mapping["summary"] = "mapped"  # type: ignore[assignment]
    mapping["confidence"] = 0.25  # type: ignore[assignment]
    assert result("x").summary == "x"


def test_eight_tasks_really_run_concurrently() -> None:
    async def scenario() -> None:
        active = 0
        max_active = 0
        entered = 0
        release = asyncio.Event()

        async def runner(request: Any) -> SubagentResult:
            nonlocal active, max_active, entered
            active += 1
            entered += 1
            max_active = max(max_active, active)
            if entered == 8:
                release.set()
            try:
                await asyncio.wait_for(release.wait(), timeout=1.0)
            finally:
                active -= 1
            return result(request.prompt, task_id=request.task_id)

        tasks = [SubagentTask(id=f"t{i}", prompt=f"task {i}") for i in range(8)]
        results = await SubagentManager(runner=runner).run_parallel(tasks, concurrency=8)

        assert len(results) == 8
        assert max_active == 8
        assert {r.task_id for r in results} == {f"t{i}" for i in range(8)}
        assert all(r.state == SubagentState.COMPLETED for r in results)

    run(scenario())


def test_run_8_parallel_convenience_runs_up_to_eight() -> None:
    async def scenario() -> None:
        active = 0
        max_active = 0

        async def runner(request: Any) -> SubagentResult:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return result(request.prompt)

        tasks = [SubagentTask(id=f"eight-{i}", prompt=str(i)) for i in range(8)]
        results = await run_8_parallel(tasks, runner=runner)
        assert len(results) == 8
        assert max_active == 8
        assert all(r.state == SubagentState.COMPLETED for r in results)

    run(scenario())


def test_concurrency_cap_limits_active_runners() -> None:
    async def scenario() -> None:
        active = 0
        max_active = 0
        started = 0
        cap_reached = asyncio.Event()

        async def runner(request: Any) -> SubagentResult:
            nonlocal active, max_active, started
            active += 1
            started += 1
            max_active = max(max_active, active)
            if started == 3:
                cap_reached.set()
            await asyncio.sleep(0.02)
            active -= 1
            return result(request.prompt)

        tasks = [SubagentTask(id=f"cap-{i}", prompt=str(i)) for i in range(12)]
        results = await SubagentManager(runner=runner).run_parallel(tasks, concurrency=3)
        assert max_active == 3
        assert len(results) == 12
        assert all(r.state == SubagentState.COMPLETED for r in results)

    run(scenario())


def test_exception_capture_isolated_per_task_and_return_exceptions() -> None:
    async def scenario() -> None:
        async def runner(request: Any) -> SubagentResult:
            if request.task_id == "bad":
                raise RuntimeError("boom")
            await asyncio.sleep(0)
            return result("fine")

        tasks = [
            SubagentTask(id="good-1", prompt="a"),
            SubagentTask(id="bad", prompt="b"),
            SubagentTask(id="good-2", prompt="c"),
        ]
        results = await SubagentManager(runner=runner).run_parallel(tasks, concurrency=8, return_exceptions=True)
        assert [r.task_id for r in results] == ["good-1", "bad", "good-2"]
        assert results[0].state == SubagentState.COMPLETED
        assert results[2].state == SubagentState.COMPLETED
        bad = results[1]
        assert bad.state == SubagentState.FAILED
        assert "boom" in (bad.error or "")
        assert any("boom" in blocker for blocker in bad.blockers)
        assert isinstance(bad.exception, RuntimeError)
        assert bad.changed_approach_recommendation
        assert "changed approach" in bad.changed_approach_recommendation.lower()

    run(scenario())


def test_exception_propagation_when_return_exceptions_false() -> None:
    async def scenario() -> None:
        async def runner(request: Any) -> SubagentResult:
            if request.task_id == "bad":
                raise RuntimeError("propagate me")
            return result("ok")

        with pytest.raises(RuntimeError, match="propagate me"):
            await SubagentManager(runner=runner).run_parallel(
                [SubagentTask(id="bad", prompt="x")],
                return_exceptions=False,
            )

    run(scenario())


def test_cancellation_cancels_running_task_and_runs_cleanup() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        cleaned: list[str] = []
        cancelled_inside_runner = False

        async def runner(request: Any) -> SubagentResult:
            nonlocal cancelled_inside_runner
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_inside_runner = True
                raise
            return result("unreachable")  # pragma: no cover

        manager = SubagentManager(runner=runner, cleanup_callbacks=[lambda r: cleaned.append(r.task_id)])
        task_id = manager.spawn(SubagentTask(id="cancel-me", prompt="wait"))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert manager.cancel(task_id) is True
        cancelled_result = await asyncio.wait_for(manager.join(task_id), timeout=1.0)

        assert cancelled_result.state == SubagentState.CANCELLED
        assert cancelled_result.error
        assert cancelled_result.confidence == 0.0
        assert cancelled_inside_runner is True
        assert cleaned == [task_id]
        snapshot = manager.result(task_id)
        assert snapshot is not None and snapshot.state == SubagentState.CANCELLED
        listed = {item.id: item for item in manager.list()}
        assert listed[task_id].state == SubagentState.CANCELLED

    run(scenario())


def test_cancellation_of_run_parallel_task() -> None:
    async def scenario() -> None:
        started = asyncio.Event()

        async def runner(request: Any) -> SubagentResult:
            started.set()
            await asyncio.Event().wait()
            return result("unreachable")  # pragma: no cover

        manager = SubagentManager(runner=runner)
        # Use spawn for direct cancellation; run_parallel cancellation propagation is
        # tested separately below with an outer cancelled caller.
        task_id = manager.spawn(SubagentTask(id="cancelled", prompt="x"))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        manager.cancel(task_id)
        results = await manager.join([task_id])
        assert results[0].state == SubagentState.CANCELLED

    run(scenario())


def test_timeout_per_attempt_and_cleanup_and_changed_approach() -> None:
    async def scenario() -> None:
        attempts = 0
        cleaned: list[SubagentState] = []

        async def runner(request: Any) -> SubagentResult:
            nonlocal attempts
            attempts += 1
            await asyncio.sleep(1.0)
            return result("late")  # pragma: no cover

        async def cleanup(item: SubagentResult) -> None:
            cleaned.append(item.state)

        task = SubagentTask(id="slow", prompt="slow task", timeout_seconds=0.01, retries=0)
        task.cleanup = cleanup
        results = await SubagentManager(runner=runner).run_parallel([task], concurrency=1)
        timed_out = results[0]
        assert timed_out.state == SubagentState.TIMED_OUT
        assert "timed out" in (timed_out.error or "")
        assert timed_out.changed_approach_recommendation
        assert "changed approach" in timed_out.changed_approach_recommendation.lower()
        assert "smaller" in timed_out.changed_approach_recommendation.lower() or "reduce" in timed_out.changed_approach_recommendation.lower()
        assert cleaned == [SubagentState.TIMED_OUT]
        assert attempts == 1

    run(scenario())


def test_timeout_can_retry_with_changed_approach_recommendation() -> None:
    async def scenario() -> None:
        requests: list[Any] = []

        async def runner(request: Any) -> SubagentResult:
            requests.append(request)
            if request.attempt == 1:
                await asyncio.sleep(1.0)
            return result("second attempt changed approach")

        task = SubagentTask(id="retry-timeout", prompt="x", timeout_seconds=0.01, retries=1)
        results = await SubagentManager(runner=runner).run_parallel([task])
        assert results[0].state == SubagentState.COMPLETED
        assert len(requests) == 2
        retry = requests[1]
        assert retry.attempt == 2
        assert retry.changed_approach_recommendation
        assert "changed approach" in retry.changed_approach_recommendation.lower()
        assert any("Retry with a changed approach" in message["content"] for message in retry.messages)

    run(scenario())


def test_no_shared_history_fresh_context_and_read_only_shared_context() -> None:
    async def scenario() -> None:
        shared = {"facts": ["alpha"], "nested": {"value": 1}, "owner": "caller"}
        shared_snapshot = {"facts": ["alpha"], "nested": {"value": 1}, "owner": "caller"}
        observed_messages: list[list[dict[str, str]]] = []
        observed_system_prompts: list[str] = []

        async def runner(request: Any) -> SubagentResult:
            observed_messages.append([dict(message) for message in request.messages])
            observed_system_prompts.append(request.system_prompt)
            assert request.messages[0]["content"] == request.system_prompt
            assert len(request.messages) == 2
            # Pollute only this private request; it must not affect any other task.
            request.messages.append({"role": "user", "content": "private pollution"})
            request.messages[1]["content"] += "\nprivate mutation"
            # Shared mapping is read-only recursively.
            with pytest.raises((TypeError, AttributeError)):
                request.shared_context["owner"] = "runner"  # type: ignore[index]
            with pytest.raises((TypeError, AttributeError)):
                request.shared_context["facts"].append("beta")  # type: ignore[union-attr]
            return result(request.task.prompt)

        tasks = [
            SubagentTask(id="a", prompt="A", context={"private": "a"}),
            SubagentTask(id="b", prompt="B", context={"private": "b"}),
            SubagentTask(id="c", prompt="C"),
        ]
        results = await SubagentManager(runner=runner).run_parallel(tasks, shared_context=shared, concurrency=8)
        assert all(r.state == SubagentState.COMPLETED for r in results)
        assert shared == shared_snapshot
        assert len(observed_messages) == 3
        original_system_prompts = [message_set[0]["content"] for message_set in observed_messages]
        assert len(set(original_system_prompts)) == 1  # same role, no leaked history
        user_messages = [message_set[1]["content"] for message_set in observed_messages]
        assert any("<task>\nA\n</task>" in content for content in user_messages)
        assert any("<task>\nB\n</task>" in content for content in user_messages)
        assert any("<task>\nC\n</task>" in content for content in user_messages)
        assert not any("private pollution" in content for content in user_messages)
        assert not any("private mutation" in content for content in user_messages)
        assert all("<shared_read_only_context>" in content for content in user_messages)
        assert any("alpha" in content for content in user_messages)

    run(scenario())


def test_result_collection_and_merge_output() -> None:
    async def scenario() -> None:
        async def runner(request: Any) -> SubagentResult:
            return SubagentResult(
                summary=f"summary for {request.task_id}",
                files_read=["shared.md", f"{request.task_id}.py"],
                files_changed=[f"owned/{request.task_id}.py"],
                commands_run=["pytest -q", f"python check_{request.task_id}.py"],
                tests=["pytest -q passed"],
                findings=[f"finding {request.task_id}"],
                blockers=[],
                confidence=0.5,
                artifacts=[f"artifacts/{request.task_id}.txt"],
            )

        results = await SubagentManager(runner=runner).run_parallel(
            [SubagentTask(id="a", prompt="a"), SubagentTask(id="b", prompt="b")],
            concurrency=2,
        )
        for item in results:
            assert REQUIRED_RESULT_FIELDS <= set(item.to_dict())
        merged = merge_results(results)
        assert merged.summary.count("summary for") == 2
        assert merged.files_read.count("shared.md") == 1
        assert set(merged.files_changed) == {"owned/a.py", "owned/b.py"}
        assert merged.commands_run.count("pytest -q") == 1
        assert merged.tests.count("pytest -q passed") == 1
        assert set(merged.findings) == {"finding a", "finding b"}
        assert merged.confidence == pytest.approx(0.5)
        assert set(merged.artifacts) == {"artifacts/a.txt", "artifacts/b.txt"}
        assert merged.conflicts == []
        assert len(merged.results) == 2

    run(scenario())


def test_conflict_detection_for_files_changed_across_parallel_agents_and_merge() -> None:
    results = [
        SubagentResult(task_id="a", summary="a", files_changed=["src/app.py", "README.md"], confidence=1.0),
        SubagentResult(task_id="b", summary="b", files_changed=["./src/app.py"], confidence=1.0),
        SubagentResult(task_id="c", summary="c", files_changed=["src\\app.py"], confidence=1.0),
        SubagentResult(task_id="d", summary="d", files_changed=["src/other.py"], confidence=1.0),
        SubagentResult(task_id="e", summary="e", files_changed=["README.md", "README.md"], confidence=1.0),
    ]
    conflicts = detect_conflicts(results)
    by_file = {conflict.file: conflict.task_ids for conflict in conflicts}
    assert by_file["src/app.py"] == ["a", "b", "c"]
    assert by_file["README.md"] == ["a", "e"]
    assert "src/other.py" not in by_file
    assert len(by_file["README.md"]) == 2  # repeated mention within `e` is not a self-conflict

    merged = merge_results(results)
    assert any("multiple agents" in blocker for blocker in merged.blockers)
    assert {conflict.file for conflict in merged.conflicts} == {"src/app.py", "README.md"}


def test_dependencies_schedule_after_success_and_share_read_only_dependency_results() -> None:
    async def scenario() -> None:
        order: list[str] = []
        dependency_payloads: list[Mapping[str, Any]] = []

        async def runner(request: Any) -> SubagentResult:
            order.append(request.task_id)
            if request.task_id == "a":
                return SubagentResult(summary="A output", findings=["A finding"], confidence=1.0)
            if request.task_id == "b":
                dependency_payloads.append(request.dependency_results)
                assert "a" in request.dependency_results
                assert request.dependency_results["a"].summary == "A output"  # type: ignore[union-attr]
            return result(request.task_id)

        tasks = [
            SubagentTask(id="a", prompt="produce A"),
            SubagentTask(id="b", prompt="consume A", depends_on=["a"]),
            SubagentTask(id="c", prompt="consume B", depends_on=["b"]),
            SubagentTask(id="independent", prompt="independent"),
        ]
        results = await SubagentManager(runner=runner).run_parallel(tasks, concurrency=8)
        assert all(r.state == SubagentState.COMPLETED for r in results)
        assert order.index("a") < order.index("b") < order.index("c")
        assert order.index("independent") >= 0
        assert dependency_payloads

    run(scenario())


def test_dependency_names_failed_dependency_skipped_unknown_and_cycle() -> None:
    async def failed_dependency() -> None:
        async def runner(request: Any) -> SubagentResult:
            if request.task_id == "a":
                return SubagentResult(state=SubagentState.FAILED, error="nope", confidence=0.0)
            return result("should not run")  # pragma: no cover

        results = await SubagentManager(runner=runner).run_parallel(
            [
                SubagentTask(id="a", name="producer", prompt="a"),
                SubagentTask(id="b", prompt="b", depends_on=["producer"]),
            ]
        )
        assert results[0].state == SubagentState.FAILED
        assert results[1].state == SubagentState.SKIPPED
        assert results[1].error and "dependencies did not complete" in results[1].error

    async def invalid_graphs() -> None:
        runner = lambda request: asyncio.sleep(0, result=result("x"))  # noqa: E731
        manager = SubagentManager(runner=runner)
        with pytest.raises(ValueError, match="unknown dependency"):
            await manager.run_parallel([SubagentTask(id="a", prompt="a", depends_on=["missing"])])
        with pytest.raises(ValueError, match="cycle"):
            await manager.run_parallel(
                [
                    SubagentTask(id="a", prompt="a", depends_on=["b"]),
                    SubagentTask(id="b", prompt="b", depends_on=["a"]),
                ]
            )

    run(failed_dependency())
    run(invalid_graphs())


def test_retries_with_changed_approach_not_identical_retry() -> None:
    async def scenario() -> None:
        requests: list[Any] = []

        async def runner(request: Any) -> SubagentResult:
            requests.append(request)
            if request.attempt == 1:
                return SubagentResult(
                    state=SubagentState.FAILED,
                    summary="first failed",
                    error="assertion failed in broad test",
                    commands_run=["pytest"],
                    blockers=["broad test failed"],
                    confidence=0.0,
                )
            return result("changed method passed")

        task = SubagentTask(id="retry", prompt="fix and test", retries=1)
        results = await SubagentManager(runner=runner).run_parallel([task])
        assert results[0].state == SubagentState.COMPLETED
        assert results[0].attempts == 2
        assert len(requests) == 2
        first, second = requests
        assert first.messages != second.messages
        assert first.task_id == second.task_id
        assert second.attempt == first.attempt + 1
        assert second.changed_approach_recommendation
        assert second.changed_approach_recommendation != "repeat identical attempt"
        assert second.previous_error
        assert "changed approach" in second.changed_approach_recommendation.lower()
        assert any("materially different method" in message["content"] for message in second.messages)
        # Retry context is freshly rendered; no first-attempt private messages leak.
        assert len(second.messages) == 2

    run(scenario())


def test_retry_exception_capture_exhaustion_and_changed_approach_recommendation_helper() -> None:
    async def scenario() -> None:
        attempts = 0

        async def runner(request: Any) -> SubagentResult:
            nonlocal attempts
            attempts += 1
            raise ValueError("schema parse failed")

        results = await SubagentManager(runner=runner).run_parallel(
            [SubagentTask(id="x", prompt="x", retries=2)],
            return_exceptions=True,
        )
        assert attempts == 3
        assert results[0].state == SubagentState.FAILED
        assert results[0].attempts == 3
        assert results[0].changed_approach_recommendation
        recommendation = recommend_changed_approach(ValueError("schema parse failed"), attempt=2)
        assert "changed approach" in recommendation.lower()
        assert "schema-valid" in recommendation.lower() or "schema" in recommendation.lower()

    run(scenario())


def test_workspace_partitioning_helpers_disjoint_and_tasks(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "src" / "a.py").write_text("a", encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("b", encoding="utf-8")
    (tmp_path / "tests" / "test_a.py").write_text("t", encoding="utf-8")
    (tmp_path / ".git" / "ignored.py").write_text("x", encoding="utf-8")
    (tmp_path / "__pycache__" / "ignored.py").write_text("x", encoding="utf-8")
    (tmp_path / "README.md").write_text("docs", encoding="utf-8")

    simple = partition_paths(["a", "b", "a", "./c", "d", "e"], 4)
    assert sorted(item for part in simple for item in part) == ["a", "b", "c", "d", "e"]
    flattened = [path for part in simple for path in part]
    assert len(flattened) == len(set(flattened))

    partitions = partition_workspace(tmp_path, 8, patterns=["**/*.py"])
    assert len(partitions) == 8
    all_files = [path for part in partitions for path in part]
    assert sorted(all_files) == ["src/a.py", "src/b.py", "tests/test_a.py"]
    assert len(all_files) == len(set(all_files))
    assert not any(path.startswith(".git/") or "__pycache__" in path for path in all_files)

    generated = partitioned_tasks("Review assigned files", tmp_path, 4, patterns=["**/*.py"])
    ownership = [set(task.workspace_partition) for task in generated]
    seen: set[str] = set()
    for partition in ownership:
        assert seen.isdisjoint(partition)
        seen.update(partition)
    assert NO_SHARED_MODIFICATIONS in generated[0].prompt


def test_cleanup_on_success_failure_and_manager_cleanup_cancel() -> None:
    async def scenario() -> None:
        cleaned: list[tuple[str, SubagentState]] = []

        async def runner(request: Any) -> SubagentResult:
            if request.task_id == "fail":
                raise RuntimeError("boom")
            return result("ok")

        async def cleanup(item: SubagentResult) -> None:
            cleaned.append((item.task_id, item.state))

        manager = SubagentManager(runner=runner, cleanup_callbacks=[cleanup])
        results = await manager.run_parallel(
            [SubagentTask(id="ok", prompt="ok"), SubagentTask(id="fail", prompt="fail")],
            concurrency=2,
        )
        assert {state for _task_id, state in cleaned} == {SubagentState.COMPLETED, SubagentState.FAILED}
        assert len(cleaned) == 2

        async def wait_forever(request: Any) -> SubagentResult:
            await asyncio.Event().wait()
            return result("unreachable")  # pragma: no cover

        manager2 = SubagentManager(runner=wait_forever, cleanup_callbacks=[cleanup])
        task_id = manager2.spawn(SubagentTask(id="pending", prompt="wait"))
        await asyncio.sleep(0)
        await manager2.cleanup(cancel=True, clear=True)
        assert (task_id, SubagentState.CANCELLED) in cleaned
        assert manager2.list() == []
        assert results

    run(scenario())


def test_config_constructor_progress_callbacks_and_spawn_join_list_result() -> None:
    async def scenario() -> None:
        events: list[Any] = []
        sync_events: list[str] = []

        async def runner(request: Any) -> SubagentResult:
            await asyncio.sleep(0.01)
            return SubagentResult(summary="done", confidence=0.75)

        async def on_progress(event: Any) -> None:
            events.append(event)

        config = SubagentConfig(
            runner=runner,
            concurrency=8,
            shared_context={"readonly": True},
            progress_callbacks=[lambda event: sync_events.append(event.event)],
        )
        manager = SubagentManager(config=config, on_progress=on_progress)
        task_id = manager.spawn(SubagentTask(id="tracked", name="tracked-name", prompt="x"))
        assert task_id == "tracked"
        snapshot = {item.id: item for item in manager.list(state=SubagentState.PENDING)}.get(task_id)
        # It may already be running by the time list() is called.
        if snapshot is None:
            snapshot = {item.id: item for item in manager.list()}[task_id]
        assert snapshot.name == "tracked-name"
        assert snapshot.role == "general"
        assert snapshot.workspace_partition == []
        assert snapshot.depends_on == []
        pending_or_running = {item.id for item in manager.list()}
        assert task_id in pending_or_running

        joined = await manager.join(task_id)
        assert joined.state == SubagentState.COMPLETED
        assert joined.summary == "done"
        assert joined.confidence == pytest.approx(0.75)
        fetched = manager.result(task_id)
        assert fetched == joined
        assert fetched is not joined  # caller cannot mutate manager state accidentally
        all_results = await manager.join()
        assert any(item.task_id == task_id for item in all_results)
        assert "spawned" not in sync_events  # lifecycle starts with queued/started/attempt...
        event_names = {event.event for event in events}
        assert {"started", "attempt_started", "attempt_completed", "completed", "cleanup"} <= event_names
        assert event_names.intersection(sync_events)
        assert any(event.task_id == task_id for event in events)
        assert any(event.result is not None and event.result.state == SubagentState.COMPLETED for event in events if event.event == "completed")

    run(scenario())


def test_progress_callback_failures_do_not_change_results() -> None:
    async def scenario() -> None:
        async def runner(request: Any) -> SubagentResult:
            return result("ok")

        def bad_callback(event: Any) -> None:
            raise RuntimeError("rendering failed")

        async def bad_async_callback(event: Any) -> None:
            raise RuntimeError("async rendering failed")

        results = await SubagentManager(runner=runner).run_parallel(
            [SubagentTask(id="x", prompt="x")],
            on_progress=bad_callback,
            progress_callbacks=[bad_async_callback],
        )
        assert results[0].state == SubagentState.COMPLETED

    run(scenario())


def test_outer_cancellation_cancels_children_and_cleans_up() -> None:
    async def scenario() -> None:
        started_count = 0
        all_started = asyncio.Event()
        cancelled_children = 0
        cleaned: list[str] = []

        async def runner(request: Any) -> SubagentResult:
            nonlocal started_count, cancelled_children
            started_count += 1
            if started_count == 4:
                all_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled_children += 1
                raise
            return result("unreachable")  # pragma: no cover

        manager = SubagentManager(runner=runner, cleanup_callbacks=[lambda r: cleaned.append(r.task_id)])
        caller = asyncio.create_task(
            manager.run_parallel([SubagentTask(id=f"c{i}", prompt=str(i)) for i in range(4)], concurrency=4)
        )
        await asyncio.wait_for(all_started.wait(), timeout=1.0)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert cancelled_children == 4
        assert len(cleaned) == 4

    run(scenario())


def test_invalid_concurrency_retries_timeout_and_unknown_task() -> None:
    async def scenario() -> None:
        async def runner(request: Any) -> SubagentResult:
            return result("x")

        manager = SubagentManager(runner=runner)
        with pytest.raises(ValueError, match="concurrency"):
            await manager.run_parallel([], concurrency=0)
        with pytest.raises(ValueError, match="retries"):
            await manager.run_parallel([SubagentTask(prompt="x")], retries=-1)
        with pytest.raises(ValueError, match="timeout"):
            await manager.run_parallel([SubagentTask(prompt="x")], timeout_seconds=0)
        with pytest.raises(KeyError):
            await manager.join("missing")
        with pytest.raises(KeyError):
            manager.result("missing")
        with pytest.raises(KeyError):
            manager.cancel("missing")

    run(scenario())

