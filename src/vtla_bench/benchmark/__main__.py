"""``python -m vtla_bench.benchmark`` 命令行。

子命令：``validate`` 查契约、``judge`` 判一集或整批、``aggregate`` 出榜、``leaderboard`` 多提交出榜、
``synth`` 造合成集、``rescore`` 用另一版规则包对历史 episode 重打分、``perturb`` 生成配对扰动实例 manifest、
``rules list`` 列出可选规则包。

编排方（SimService 平台）以 ``python -I -m vtla_bench.benchmark <子命令>`` 子进程调用：``judge`` 每判完
一集在 stdout 打一行 ``JUDGE {json}``；``--reports-dir`` 把报告写到 episode 之外，锁步录制保持不可变。

重打分是这个 benchmark 的核心能力：规则改版后不用重跑仿真，直接对已有日志再判一次，
新旧结论并存在各自的 ``reports/<judge_hash>.json`` 里。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Sequence

from . import episode as ep
from . import report as rp
from . import spec as sp
from .aggregate import aggregate_run
from .judge import JudgeError
from .judge import judge as judge_episode


def _resolve(task_id: str, runtime: str | None, rules: str | None) -> sp.ResolvedTaskSpec:
    from .scenes.catalog import available_scene_tasks, canonical_task_id, load_scene_task

    # 录制端写的旧 task_id（如 s1_can_slip_v1）与 Web 用同一张别名表。
    task_id = canonical_task_id(task_id)
    if task_id in available_scene_tasks():
        scene = load_scene_task(task_id)
        if runtime is not None or (rules is not None and rules != scene.version):
            raise ValueError("scene_override_requires_versioned_catalog")
        return scene
    task = sp.load_task_spec(sp.TASK_DIR / f"{task_id}.yaml")
    bundle = None
    if rules is not None and ("/" in rules or rules.endswith((".yaml", ".yml"))):
        # 规则包既可以给 id（版本号），也可以给文件路径；按路径载入时版本以文件内声明为准。
        bundle = sp.load_rule_bundle_file(rules)
        rules = bundle.version
    if rules is not None:
        task = sp.TaskSpec(**{**task.__dict__, "profile_ids": {**task.profile_ids, "rules": rules}})
    return sp.resolve_profiles(task, runtime_override=runtime, rules_override=bundle)


def _task_id_for(directory: pathlib.Path, override: str | None) -> str:
    if override:
        return override
    meta = json.loads((directory / ep.META_FILE).read_text(encoding="utf-8"))
    return str(meta["task_id"])


def _runtime_for(directory: pathlib.Path, override: str | None) -> str | None:
    """没显式指定时，按 episode 自己声明的 runtime profile 校验。

    真机采集的集跑在 ``real_replay_*`` 网格上，套任务默认的 ``lab_240_30`` 必然报
    ``runtime_physics_hz_mismatch``。task_id 已经是这样从 meta 读的，runtime 同理。
    """

    if override:
        return override
    meta = json.loads((directory / ep.META_FILE).read_text(encoding="utf-8"))
    profile_id = meta.get("runtime", {}).get("runtime_profile_id")
    return str(profile_id) if profile_id else None


#: 单集可恢复的数据错误：批量判分时记一行 FAIL 继续下一集，不让整批中断。
_EPISODE_ERRORS = (JudgeError, ep.EpisodeSchemaError, sp.SpecError, ValueError, OSError)


def _discover(target: str) -> list[pathlib.Path]:
    directories = ep.find_episode_dirs(target)
    if not directories:
        print(f"ERROR benchmark_no_episodes:{target}", file=sys.stderr)
    return directories


def _cmd_validate(args: argparse.Namespace) -> int:
    target = pathlib.Path(args.episode)
    directories = _discover(args.episode)
    if not directories:
        return 1
    exit_code = 0
    for directory in directories:
        # 单集保持原输出；批量时错误行带上相对批次目录的 episode 路径。
        prefix = "" if directory == target else f"{directory.relative_to(target)}: "
        try:
            errors, summary = _validate_one(directory, args)
        except _EPISODE_ERRORS as error:
            errors, summary = [str(error)], ""
        if errors:
            for item in errors:
                print(f"ERROR {prefix}{item}")
            exit_code = 1
            continue
        print(summary)
    return exit_code


def _validate_one(directory: pathlib.Path, args: argparse.Namespace) -> tuple[list[str], str]:
    record = ep.load_episode(directory)
    from .scenes.catalog import SceneTask, available_scene_tasks, canonical_task_id

    task_id = _task_id_for(directory, args.task)
    runtime = (
        args.runtime
        if canonical_task_id(task_id) in available_scene_tasks()
        else _runtime_for(directory, args.runtime)
    )
    spec = _resolve(task_id, runtime, args.rules)
    errors = ep.validate_episode(record, None if isinstance(spec, SceneTask) else spec)
    if isinstance(spec, SceneTask) and not errors:
        from .scenes.judge import judge_scene

        errors.extend(judge_scene(record, spec).as_dict()["missing_evidence"])
    summary = (
        f"ok {directory.name}: {record.n_steps} steps, {record.contacts.n_points} contact points"
    )
    return errors, summary


def _progress(directory: pathlib.Path, row: dict | None, path: pathlib.Path | None, error=None):
    """每集一行机器可读进度，键集固定；失败时 ``error`` 非空、其余结论为 null。"""

    verdict = (row or {}).get("verdict") or {}
    payload = {
        "episode": str(directory),
        "task_id": row["task_id"] if row else None,
        "passed": verdict.get("passed"),
        "status": verdict.get("status"),
        "reason": verdict.get("reason"),
        "judge_hash": row["judge_hash"] if row else None,
        "report": str(path) if path else None,
        "error": str(error) if error is not None else None,
    }
    print("JUDGE " + json.dumps(payload, ensure_ascii=False), flush=True)


def _check_submission_suite(
    directory: pathlib.Path,
    meta: dict,
    args: argparse.Namespace,
    *,
    attempt: dict | None = None,
) -> None:
    from .submission import (
        SubmissionError,
        find_submission_manifest,
        load_submission_manifest,
        require_suite_version,
    )

    manifest_path = find_submission_manifest(
        directory, getattr(args, "submission_manifest", None)
    )
    if manifest_path is None and getattr(args, "attempt_metadata", None):
        for candidate in (
            args.attempt_metadata.parent / "submission.json",
            args.attempt_metadata.parent / "result" / "submission.json",
        ):
            if candidate.is_file():
                manifest_path = candidate
                break
    if manifest_path is not None:
        manifest = load_submission_manifest(manifest_path)
        require_suite_version(meta, manifest)
        if (
            attempt is not None
            and attempt.get("request_sha256") is not None
            and attempt["request_sha256"] != manifest["request_sha256"]
        ):
            raise SubmissionError(
                f"request_sha256_mismatch:{meta.get('episode_uuid', 'unknown')}"
            )


def _cmd_judge(args: argparse.Namespace) -> int:
    directories = _discover(args.episode)
    if not directories:
        return 1
    reports_dir = getattr(args, "reports_dir", None)
    attempt = None
    if getattr(args, "attempt_metadata", None):
        attempt = json.loads(args.attempt_metadata.read_text(encoding="utf-8"))
        if not isinstance(attempt, dict):
            raise ValueError("attempt_metadata_must_be_an_object")
    exit_code = 0
    for directory in directories:
        try:
            record = ep.load_episode(directory)
            _check_submission_suite(directory, record.meta, args, attempt=attempt)
            spec = _resolve(_task_id_for(directory, args.task), args.runtime, args.rules)
            result = judge_episode(record, spec, strict=not args.lenient, attempt=attempt)
            path = rp.write_report(rp.report_base(directory, reports_dir), result)
        except _EPISODE_ERRORS as error:
            print(f"FAIL {directory.name}: {error}")
            _progress(directory, None, None, error)
            exit_code = 1
            continue
        from .scenes.judge import SceneResult

        row = result.as_dict()
        if isinstance(result, SceneResult):
            print(f"{directory.name}: {row['task_id']} {row['outcome']} -> {path.name}")
        else:
            print(
                f"{directory.name}: S={int(result.success)} P={result.progress:.3f} "
                f"G={result.grade} score={result.score} failure={result.primary_failure} "
                f"-> {path.name}"
            )
        _progress(directory, row, path)
    return exit_code


def _cmd_rules(args: argparse.Namespace) -> int:
    rows = sp.rule_bundle_catalog()
    if args.json:
        document = {"schema": "evolabs.vtla_bench.rule_bundles.v0", "bundles": rows}
        print(json.dumps(document, ensure_ascii=False, indent=2))
        return 0
    for row in rows:
        print(f"{row['id']}\t{'draft' if row['draft'] else 'release'}\t{row['path']}")
    return 0


def _cmd_catalog(args: argparse.Namespace) -> int:
    from .design_catalog import benchmark_catalog

    print(json.dumps(benchmark_catalog(), ensure_ascii=False, indent=2 if not args.json else None))
    return 0


def _cmd_scene_summary(args):
    from .scenes.summary import read_scene_reports, summarize

    document = summarize(read_scene_reports(pathlib.Path(args.run), args.judge_hash))
    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        pathlib.Path(args.out).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    args.rules = args.rules_bundle
    return _cmd_judge(args)


def _cmd_aggregate(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.run)
    reports = rp.load_reports(root, args.judge_hash)
    from .scenes.summary import read_scene_reports, summarize

    scene_reports = read_scene_reports(root, args.judge_hash)
    if scene_reports:
        payload = json.dumps(
            summarize(scene_reports), ensure_ascii=False, indent=2, allow_nan=False
        )
        (root / "scene-summary.json").write_text(payload + "\n", encoding="utf-8")
        if not reports:
            print(payload)
            return 0
        print("Five-scene reports are separate from the BBT board: scene-summary.json")
    if not reports:
        print(f"no reports under {root}", file=sys.stderr)
        return 1

    board_of_task: dict[str, str] = {}
    from .design_catalog import TASK_ALIASES

    for task_id in {str(row["task_id"]) for row in reports}:
        task_path = sp.TASK_DIR / f"{task_id}.yaml"
        if not task_path.is_file() and task_id in TASK_ALIASES:
            task_path = sp.TASK_DIR / f"{TASK_ALIASES[task_id]}.yaml"
        board_of_task[task_id] = sp.load_task_spec(task_path).board if task_path.is_file() else "A"

    summary = aggregate_run(reports, suite=args.suite, board_of_task=board_of_task)
    caveats = rp.collect_caveats(reports)
    (root / "leaderboard.json").write_text(
        json.dumps(
            rp.leaderboard_json(summary, caveats=caveats),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "summary.md").write_text(
        rp.summary_markdown(summary, caveats=caveats), encoding="utf-8"
    )
    print(rp.summary_markdown(summary, caveats=caveats))
    return 0


def _cmd_leaderboard(args: argparse.Namespace) -> int:
    from . import leaderboard as lb

    if not args.run and not args.submission:
        print("ERROR benchmark_leaderboard_no_submissions", file=sys.stderr)
        return 2
    try:
        board = lb.build_leaderboard(
            [pathlib.Path(item) for item in args.run],
            submissions=args.submission,
            judge_hash=args.judge_hash,
            suite=args.suite,
            reports_dir=args.reports_dir,
            suite_version=args.suite_version,
        )
        json_path, md_path = lb.write_leaderboard(board, args.out)
    except lb.LeaderboardError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    print(lb.summary_markdown(board))
    print(f"-> {json_path}\n-> {md_path}", file=sys.stderr)
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    from . import synthetic as sy

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [args.case] if args.case != "all" else sorted(sy.CASES)
    for name in names:
        case = sy.CASES[name]
        spec = _resolve(case.task_id, args.runtime, args.rules)
        if case.verified_occlusion:
            spec = sy.spec_with_verified_occlusion(spec)
        path = sy.make_episode(case, out, spec, seed=args.seed)
        print(f"{name} -> {path}")
    return 0


def _cmd_ingest_real(args: argparse.Namespace) -> int:
    """真机 mcap → episode。mcap 依赖惰性 import，只有跑这个子命令才需要它。"""

    from .ingest import real_episode as ri
    from .ingest.mcap_reader import IngestError

    try:
        results = ri.convert_tree(
            args.source,
            args.out,
            task_id=args.task or "bbt_two",
            hand=args.hand,
        )
    except IngestError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1

    for item in results:
        print(
            f"{item.source_name}: {item.n_ticks} ticks ({item.duration_s:.1f}s) "
            f"close={item.close_tick} open={item.open_tick} "
            f"tactile_nonzero={item.tactile_nonzero_ratio:.3f} peak={item.tactile_peak_counts} "
            f"-> {item.episode_dir.name}"
        )
    return 0


def _cmd_perturb(args: argparse.Namespace) -> int:
    from . import perturb as pt

    suite_version = args.suite_version or pt.DEFAULT_SUITE_VERSION
    extra = {}
    if args.factor == "initial_joint":
        extra["n_joints"] = args.n_joints
    try:
        instances = pt.paired_instances(
            args.task_id,
            args.factor,
            args.level,
            args.count,
            split_secret=args.split_secret,
            suite_version=suite_version,
            start_index=args.start_index,
            **extra,
        )
    except pt.PerturbationError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1

    profile = pt.load_perturbation_profile()
    document = {
        "perturbation_schema": profile["perturbation_schema"],
        "perturbation_version": profile["perturbation_version"],
        "suite_version": suite_version,
        "task_id": args.task_id,
        "factor": args.factor,
        "level": args.level,
        "count": len(instances),
        "instances": instances,
    }
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"{args.task_id}/{args.factor}/{args.level}: {len(instances)} instances -> {path}")
    else:
        print(text, end="")
    return 0


def _submission(value: str) -> tuple[str, list[pathlib.Path]]:
    """``NAME=DIR1,DIR2,...``：多个目录（例如多个单集锁步运行）合成一条名为 NAME 的提交。"""

    name, sep, dirs = value.partition("=")
    paths = [pathlib.Path(item) for item in dirs.split(",") if item]
    if not sep or not name.strip() or not paths:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR1,DIR2,...: {value!r}")
    return name.strip(), paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vtla_bench.benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", help="覆盖 meta 里的 task_id")
    common.add_argument("--runtime", help="覆盖任务的 runtime profile")
    common.add_argument("--rules", help="覆盖任务的 rules bundle 版本")

    p = sub.add_parser("validate", parents=[common], help="检查 episode 契约")
    p.add_argument("episode")
    p.set_defaults(func=_cmd_validate)

    reports = argparse.ArgumentParser(add_help=False)
    reports.add_argument(
        "--reports-dir",
        type=pathlib.Path,
        help="报告写到这里而不是写回 episode：<DIR>/<episode 目录名>-<路径哈希>/reports/<judge_hash>.json",
    )
    reports.add_argument(
        "--attempt-metadata",
        type=pathlib.Path,
        help="最终 attempt 的 JSON：attempt_index/retry_count/request_sha256/platform_fault_attempts",
    )
    reports.add_argument(
        "--submission-manifest",
        type=pathlib.Path,
        help="平台只读 submission.json；核对 episode suite_version，不回写身份",
    )

    p = sub.add_parser(
        "judge",
        parents=[common, reports],
        help="判一集，或递归判一个 run / 批次目录下的全部 episode",
    )
    p.add_argument("episode")
    p.add_argument(
        "--rules-bundle",
        dest="rules",
        help="同 --rules：规则包 id（见 rules list）或规则包文件路径",
    )
    p.add_argument("--lenient", action="store_true", help="schema 错误只记 note，不中断")
    p.set_defaults(func=_cmd_judge)

    p = sub.add_parser("rescore", parents=[common, reports], help="换规则包重打分")
    p.add_argument("episode")
    p.add_argument("--rules-bundle", required=True)
    p.add_argument("--lenient", action="store_true")
    p.set_defaults(func=_cmd_rescore)

    p = sub.add_parser("rules", help="规则包")
    rules_sub = p.add_subparsers(dest="rules_command", required=True)
    p = rules_sub.add_parser("list", help="列出可选规则包（id、版本、路径、是否 draft）")
    p.add_argument("--json", action="store_true", help="输出 JSON，供编排方做白名单")
    p.set_defaults(func=_cmd_rules)

    p = sub.add_parser("catalog", help="评测体系目录：六个任务的维度、条件、阶段、指标与触觉设计")
    p.add_argument("--json", action="store_true", help="紧凑 JSON，供平台读取")
    p.set_defaults(func=_cmd_catalog)

    p = sub.add_parser("aggregate", help="把一个 run 目录聚合成榜单")
    p.add_argument("run")
    p.add_argument("--judge-hash")
    p.add_argument("--suite", default="O6-BBT")
    p.set_defaults(func=_cmd_aggregate)

    p = sub.add_parser("scene-summary", help="五场景分任务、来源与规则汇总，不生成 BBT 总分")
    p.add_argument("run")
    p.add_argument("--judge-hash")
    p.add_argument("--out")
    p.set_defaults(func=_cmd_scene_summary)

    p = sub.add_parser("leaderboard", help="把若干 run 目录（每个一条提交）出成榜单")
    p.add_argument("run", nargs="*", help="run 目录，一个目录一条提交")
    p.add_argument(
        "--submission",
        action="append",
        default=[],
        type=_submission,
        metavar="NAME=DIR1,DIR2,...",
        help="把多个目录（如多个单集运行）合成一条提交；可重复",
    )
    p.add_argument("--out", required=True, help="输出目录，写 leaderboard.json 与 summary.md")
    p.add_argument("--judge-hash", help="只取这一版 judge 的报告；同一集有多版报告时必须给")
    p.add_argument(
        "--reports-dir", type=pathlib.Path, help="判分时用了 --reports-dir，就从同一目录读报告"
    )
    p.add_argument("--suite", default="O6-BBT")
    p.add_argument(
        "--suite-version",
        help="只出指定套件版本的榜；缺省选择当前 ISO 周，旧周输出为只读归档",
    )
    p.set_defaults(func=_cmd_leaderboard)

    p = sub.add_parser("synth", parents=[common], help="生成合成 episode")
    p.add_argument("--case", default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_synth)

    p = sub.add_parser("ingest-real", help="把真机 rosbag2/mcap 采集转换成 episode")
    p.add_argument("source", help="单个采集目录，或 0901 这样的采集根目录")
    p.add_argument("--out", required=True, help="输出 run 目录")
    p.add_argument("--task", help="落盘时使用的 task_id（默认 bbt_two）")
    p.add_argument(
        "--hand", default="right", choices=["left", "right"], help="主手，决定切分点来源"
    )
    p.set_defaults(func=_cmd_ingest_real)

    p = sub.add_parser("perturb", help="生成某任务某因子某强度的 N 个配对实例 manifest")
    p.add_argument("task_id")
    p.add_argument("--factor", required=True, help="物理或触觉因子名，见扰动 profile")
    p.add_argument("--level", default="clean", choices=["clean", "L1", "L2"])
    p.add_argument("--count", type=int, default=50, help="配对实例数（诊断量级默认 50）")
    p.add_argument("--start-index", type=int, default=0, dest="start_index")
    p.add_argument("--split-secret", default="public", dest="split_secret")
    p.add_argument("--suite-version", default=None, dest="suite_version")
    p.add_argument("--n-joints", type=int, default=6, dest="n_joints")
    p.add_argument("--out", help="输出 JSON 路径；省略则打到 stdout")
    p.set_defaults(func=_cmd_perturb)

    p = sub.add_parser(
        "generalization",
        aliases=["generalization-summary"],
        help="汇总五维泛化能力得分（可解分母 vs 闭环探针）与 L1–L4 子任务阶段漏斗",
    )
    p.add_argument("target", nargs="?", help="gate_report.json 文件路径，或包含各分布子目录的根目录")
    p.add_argument(
        "--gate-report",
        dest="gate_report",
        help="gate_report.json 文件路径（与位置参数 target 等价）",
    )
    p.add_argument("--judge-hash", help="当 target 为 episode 根目录时指定 judge_hash")
    p.add_argument(
        "--strict-coverage",
        action="store_true",
        help="缺失分母条件时直接报错退出（Fail-Closed）",
    )
    p.add_argument("--out-json", help="输出泛化汇总 JSON 路径")
    p.add_argument("--out-md", help="输出泛化汇总 Markdown 路径")
    p.set_defaults(func=_cmd_generalization)

    return parser


def _cmd_generalization(args: argparse.Namespace) -> int:
    from . import generalization as gn

    raw_target = getattr(args, "gate_report", None) or args.target
    if not raw_target:
        print("ERROR generalization_summary_target_missing", file=sys.stderr)
        return 1
    strict = bool(getattr(args, "strict_coverage", False))
    target = pathlib.Path(raw_target)
    try:
        if target.is_file():
            gate_doc = json.loads(target.read_text(encoding="utf-8"))
            summary = gn.summarize_gate_report(
                gate_doc, gate_dir=target.parent, judge_hash=args.judge_hash, strict_coverage=strict
            )
        elif (target / "gate_report.json").is_file():
            gate_doc = json.loads((target / "gate_report.json").read_text(encoding="utf-8"))
            summary = gn.summarize_gate_report(
                gate_doc, gate_dir=target, judge_hash=args.judge_hash, strict_coverage=strict
            )
        else:
            if not target.is_dir():
                raise gn.GeneralizationError(f"generalization_target_not_found:{target}")
            runs: dict[str, list[dict]] = {}
            for sub_dir in sorted(p for p in target.iterdir() if p.is_dir()):
                reps = gn.load_condition_reports(sub_dir, judge_hash=args.judge_hash)
                if reps:
                    runs[sub_dir.name] = reps
            summary = gn.summarize_generalization_runs(runs, strict_coverage=strict)
    except gn.GeneralizationError as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1
    text_json = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    text_md = gn.generalization_markdown(summary)
    if args.out_json:
        pathlib.Path(args.out_json).write_text(text_json, encoding="utf-8")
    if args.out_md:
        pathlib.Path(args.out_md).write_text(text_md, encoding="utf-8")
    print(text_md, end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
