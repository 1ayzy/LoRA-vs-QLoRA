import argparse
import json
import re
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator


METHODS = ("lora", "qlora")
LABELS = {"lora": "LoRA", "qlora": "QLoRA"}
COLORS = {"lora": "#2166ac", "qlora": "#b34e00"}
MARKERS = {"lora": "o", "qlora": "s"}
STYLES = {"lora": "-", "qlora": "--"}
METRICS = ("training_seconds", "peak_vram_mib", "peak_reserved_mib", "tokens_per_second")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(read, name):
    return pd.read_csv(BytesIO(read(name)), float_precision="round_trip")


def read_run(read, folder, batch, method, warmup, config):
    info = json.loads(read(f"{folder}/run.json"))
    history = read_csv(read, f"{folder}/train_loss.csv")
    examples = config["train_examples"]
    epochs = config["epochs"]
    tokens_per_example = config["targets_per_example"]
    steps = examples // batch * epochs
    tokens = examples * epochs * tokens_per_example
    expected_precision = "fp16" if method == "lora" else "4-bit NF4"
    check(
        (info["run_type"], info["method"], info["device"], info["steps"]) == ("full", method, "cuda", steps)
        and info["base_precision"] == expected_precision
        and info["model_compute_precision"] == "fp16" and info["trainable_precision"] == "float32"
        and info["double_quantization"] == (method == "qlora")
        and info["optimizer"] == "Adam"
        and info.get("batch_size", 4) == batch and info.get("warmup_steps", 0) == warmup,
        f"Unexpected configuration in {folder}",
    )
    check(
        np.array_equal(history["step"], np.arange(1, steps + 1))
        and np.array_equal(history["epoch"], np.repeat(np.arange(1, epochs + 1), examples // batch))
        and (history["target_tokens"] == batch * tokens_per_example).all()
        and history["target_tokens"].sum() == tokens
        and np.isfinite(history["batch_loss_before_update"]).all(),
        f"Invalid training history in {folder}",
    )
    seconds = float(info["training_seconds"])
    allocated = float(info["peak_vram_mib"])
    reserved = float(info["peak_reserved_mib"])
    before = float(info["pre_training_allocated_mib"])
    check(np.isfinite([seconds, allocated, reserved, before]).all()
          and seconds > 0 and reserved >= allocated >= before > 0, f"Invalid measurements in {folder}")
    return {
        "method": method, "gpu": info["gpu"], "batch_size": batch, "warmup_steps": warmup,
        "steps": steps, "target_tokens": tokens, "training_seconds": seconds,
        "tokens_per_second": tokens / seconds, "peak_vram_mib": allocated,
        "peak_reserved_mib": reserved, "pre_training_allocated_mib": before,
        "base_sha256": info["base_sha256"], "input_sha256": json.dumps(info["input_sha256"], sort_keys=True),
        "versions": json.dumps(info["versions"], sort_keys=True),
    }


def find_series(project, prefix):
    sources = {}
    for folder in (project, project / "results"):
        if not folder.is_dir():
            continue
        for path in folder.glob(prefix + "_*"):
            match = re.fullmatch(rf"{prefix}_(\d+)(?:\.zip)?", path.name)
            if not match:
                continue
            number = int(match[1])
            if path.is_file() and path.suffix == ".zip":
                sources.setdefault(number, path)
            elif path.is_dir() and (path / "runs.csv").is_file():
                if folder == project or (path / "model.json").is_file():
                    sources[number] = path
    return sorted(sources.items())


def load_measurements(path, series, config, sweep=False):
    if not (path / "model.json").is_file():
        return read_series(path, series, config, sweep)
    meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
    data = pd.read_csv(path / "runs.csv", float_precision="round_trip")
    check(meta["benchmark"] == ("batch_size" if sweep else "benchmark_full"), f"Unexpected benchmark: {path}")
    expected = {(size, repeat, method) for size in meta["batch_sizes"]
                for repeat in range(1, meta["repeats"] + 1) for method in METHODS}
    keys = set(zip(data.batch_size, data.repeat, data.method))
    check(keys == expected and len(data) == len(expected), f"Invalid pairs in {path}")
    tokens = config["train_examples"] * config["epochs"] * config["targets_per_example"]
    check((data.steps * data.batch_size == config["train_examples"] * config["epochs"]).all()
          and (data.target_tokens == tokens).all() and (data.training_seconds > 0).all()
          and np.isfinite(data[list(METRICS)]).all().all()
          and (data.peak_reserved_mib >= data.peak_vram_mib).all()
          and (data.peak_vram_mib >= data.pre_training_allocated_mib).all(), f"Invalid measurements: {path}")
    data["tokens_per_second"] = data.target_tokens / data.training_seconds
    data["series"] = series
    data["gpu"] = meta["gpu"]
    data["warmup_steps"] = meta["warmup_steps"]
    data["base_sha256"] = meta["configuration"]["base_sha256"]
    data["input_sha256"] = json.dumps(meta["input_sha256"], sort_keys=True)
    data["versions"] = data.method.map({m: json.dumps(meta["methods"][m]["versions"], sort_keys=True)
                                        for m in METHODS})
    return data


def read_series(path, series, config, sweep=False):
    with ExitStack() as stack:
        if path.is_dir():
            def read(name):
                return (path / name).read_bytes()

            def contains(name):
                return (path / name).is_file()
        else:
            archive = stack.enter_context(ZipFile(path))
            check(archive.testzip() is None, f"Damaged ZIP: {path}")
            read = archive.read
            members = set(archive.namelist())
            contains = members.__contains__
        table = read_csv(read, "runs.csv")
        tokens = config["train_examples"] * config["epochs"] * config["targets_per_example"]
        if sweep:
            protocol = json.loads(read("protocol.json"))
            batch_sizes = protocol["batch_sizes"]
            warmup = protocol["warmup_steps"]
            check(protocol["epochs"] == config["epochs"] and protocol["training_examples"] == config["train_examples"]
                  and protocol["target_tokens_per_run"] == tokens
                  and all(size > 0 and config["train_examples"] % size == 0 for size in batch_sizes),
                  "Unexpected batch protocol")
            keys = {(size, repeat, method) for size in batch_sizes
                    for repeat in range(1, protocol["repeats"] + 1) for method in METHODS}
            success = (table.exit_code == 0) & (table.status == "ok")
        else:
            table = table.assign(batch_size=config["batch_size"], repeat=table["pair"])
            warmup = 0
            keys = {(config["batch_size"], repeat, method) for repeat in table.repeat for method in METHODS}
            success = (table.exit_code == 0) & (table.run_type == "full") & table.steps.notna()
        check(not table.duplicated(["batch_size", "repeat", "method"]).any()
              and set(zip(table.batch_size, table.repeat, table.method)) <= keys, f"Unexpected pairs in {path}")
        table = table[success]
        complete = table.groupby(["batch_size", "repeat"])["method"].transform("size") == len(METHODS)
        table = table[complete]
        if len(table) != len(keys):
            print(f"{path.name}: сохранено {len(table)} из {len(keys)} замеров в завершённых парах.")
        records = []
        for row in table.itertuples(index=False):
            folder = (f"repeat_{row.repeat:02d}_batch_{row.batch_size:03d}_{row.method}"
                      if sweep else f"{row.repeat:02d}_{row.method}")
            check(contains(f"{folder}.log"), f"Missing log {folder}")
            run = read_run(read, folder, row.batch_size, row.method, warmup, config)
            for name in ("steps", "target_tokens", "training_seconds", "peak_vram_mib",
                         "peak_reserved_mib", "pre_training_allocated_mib"):
                check(np.isclose(getattr(row, name), run[name], rtol=1e-12, atol=1e-12),
                      f"CSV and run.json disagree in {folder}: {name}")
            check(np.isclose(row.target_tokens_per_second, run["tokens_per_second"], rtol=1e-12),
                  f"Throughput disagrees in {folder}")
            records.append(dict(run, source=path.name, run_folder=folder, series=series, repeat=row.repeat))
    return pd.DataFrame(records)


def summarize(data, groups):
    summary = data.groupby(groups)[list(METRICS)].agg(["count", "mean", "median", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def make_plots(base, batch_stats, batch_comparison, gpu_stats, paired, delta, interval, gpu, tokens, batch_size):
    batches = batch_comparison.index.to_numpy() if batch_comparison is not None else []
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
        "axes.titleweight": "bold", "axes.labelsize": 8, "axes.spines.right": False,
        "axes.spines.top": False, "axes.linewidth": 0.65, "axes.axisbelow": True,
        "axes.formatter.use_locale": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "grid.color": "#dfe3e8", "grid.linewidth": 0.55,
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "skebob", "savefig.facecolor": "white",
    })

    def panels(caption):
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.85))
        fig.subplots_adjust(left=.12, right=.985, bottom=.26, top=.865, wspace=.34)
        fig.text(.5, .047, caption, ha="center", va="bottom", fontsize=7, linespacing=1.35)
        for axis in axes:
            axis.grid(axis="y")
            axis.tick_params(length=2.5, width=.6)
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
        return fig, axes

    def save(fig, name):
        folder = base / name
        folder.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "svg", "pdf"):
            metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}}
            fig.savefig(folder / f"{name}.{extension}", dpi=450, metadata=metadata.get(extension))
        plt.close(fig)

    def batch_axis(axis):
        axis.set_xscale("log", base=2)
        axis.xaxis.set_major_locator(FixedLocator(batches))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: str(int(value))))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xlim(batches[0] / 1.2, batches[-1] * 1.2)
        axis.set_xlabel("Размер батча")

    def curves(axis, metric, scale=1, errors=False):
        for method in METHODS:
            rows = batch_stats[batch_stats.method == method].sort_values("batch_size")
            deviation = rows[f"{metric}_std"] / scale
            axis.errorbar(
                rows.batch_size, rows[f"{metric}_mean"] / scale,
                yerr=deviation if errors and deviation.notna().any() else None,
                color=COLORS[method], marker=MARKERS[method], linestyle=STYLES[method],
                linewidth=1.15, markersize=3.3, markerfacecolor="white" if method == "qlora" else COLORS[method],
                capsize=2, label=LABELS[method],
            )
        axis.legend(frameon=False, loc="upper left")
        axis.set_ylim(bottom=0)

    if batch_stats is not None:
        counts = batch_stats.training_seconds_count
        counts_label = str(counts.min()) if counts.min() == counts.max() else f"{counts.min()}–{counts.max()}"
        fig, (left, right) = panels(f"{gpu} · повторов на размер батча и метод: {counts_label}\n"
                                   "Пик выделенной памяти по данным PyTorch")
        for axis in (left, right):
            batch_axis(axis)
        left.set_title("(а) Пиковая видеопамять", loc="left")
        left.set_ylabel("МиБ")
        curves(left, "peak_vram_mib")
        right.set_title("(б) Экономия памяти QLoRA", loc="left")
        right.set_ylabel("% от пика LoRA")
        right.plot(batches, batch_comparison.saving_pct, color=COLORS["qlora"], marker="s",
                   markersize=3.5, linewidth=1.15)
        right.margins(y=.16)
        if batch_comparison.saving_pct.min() >= 0:
            right.set_ylim(bottom=0)
        for batch in dict.fromkeys((batches[0], batches[-1])):
            value = batch_comparison.loc[batch, "saving_pct"]
            right.annotate(f"{value:.2f}%".replace(".", ","), (batch, value), xytext=(0, 5),
                           textcoords="offset points", ha="left" if batch == batches[0] else "right", fontsize=7)
        save(fig, "graph_vram")

        fig, (left, right) = panels(
            f"{gpu} · {tokens:,} целевых токенов за запуск · повторов: {counts_label}\n".replace(",", " ")
            + ("Полосы показывают ±1 выборочное стандартное отклонение"
               if counts.max() >= 2 else "По одному измерению на размер батча и метод")
        )
        for axis in (left, right):
            batch_axis(axis)
        left.set_title("(а) Пропускная способность", loc="left")
        left.set_ylabel("Тыс. целевых токенов/с")
        curves(left, "tokens_per_second", 1000, errors=True)
        right.set_title("(б) Замедление QLoRA", loc="left")
        right.set_ylabel("% к времени LoRA")
        deviation = batch_comparison.paired_slowdown_sd_pct
        right.errorbar(batches, batch_comparison.paired_slowdown_mean_pct,
                       yerr=deviation if deviation.notna().any() else None, color=COLORS["qlora"],
                       marker="s", markersize=3.5, linewidth=1.15, capsize=2)
        if (batch_comparison.paired_slowdown_mean_pct - deviation.fillna(0)).min() >= 0:
            right.set_ylim(bottom=0)
        save(fig, "graph_performance")

    if gpu_stats is not None:
        fig, (left, right) = panels(
            f"Батч {batch_size}, без прогрева · Tesla T4: 1 запуск · {gpu}: {len(paired)} на метод\n"
            + (f"Полосы времени на {gpu} показывают ±1 выборочное стандартное отклонение"
               if len(paired) >= 2 else "По одному измерению на видеокарту и метод")
        )
        for axis, metric, title, unit in (
            (left, "training_seconds", "(а) Время обучения", "с"),
            (right, "peak_vram_mib", "(б) Пиковая видеопамять", "МиБ"),
        ):
            for number, method in enumerate(METHODS):
                rows = gpu_stats[gpu_stats.method == method].set_index("gpu").loc[["Tesla T4", gpu]]
                positions = np.arange(2) + (number - .5) * .35
                heights = rows[f"{metric}_mean"].to_numpy()
                axis.bar(positions, heights, width=.32, color=COLORS[method], label=LABELS[method],
                         hatch="" if method == "lora" else "//", edgecolor="white", linewidth=.35)
                if metric == "training_seconds" and len(paired) >= 2:
                    axis.errorbar(positions[1], heights[1], yerr=float(rows.iloc[1][f"{metric}_std"]),
                                  color="#222222", capsize=2.5, fmt="none", linewidth=.9)
            axis.set_title(title, loc="left")
            axis.set_ylabel(unit)
            axis.set_xticks([0, 1], ["Tesla T4", gpu])
            axis.margins(y=.10)
        left.legend(frameon=False, loc="upper right")
        save(fig, "graph_gpu_comparison")

    if paired is not None:
        fig, (left, right) = panels(
            f"{gpu} · батч {batch_size} · пар без прогрева: {len(paired)}\n"
            + ("Справа показаны парные разницы, их среднее и 95%-й t-интервал"
               if interval is not None else "Справа показана разница времени в единственной паре")
        )
        left.set_title("(а) Измерения по парам", loc="left")
        left.set_ylabel("Время обучения, с")
        left.yaxis.set_major_locator(MultipleLocator(.25))
        for row in paired.itertuples():
            left.plot([0, 1], [row.lora, row.qlora], color="#7b848e", alpha=.67, linewidth=.75, zorder=1)
        for position, method in enumerate(METHODS):
            left.scatter(np.full(len(paired), position), paired[method], s=15, color=COLORS[method],
                         marker=MARKERS[method], zorder=2)
        left.set_xlim(-.35, 1.35)
        left.set_xticks([0, 1], ["LoRA", "QLoRA"])
        right.set_title("(б) Разница QLoRA − LoRA", loc="left")
        right.set_ylabel("Разница времени, с")
        right.scatter(np.linspace(-.11, .11, len(delta)), delta, color="#7b848e", s=14)
        average = delta.mean()
        error = [[average - interval[0]], [interval[1] - average]] if interval is not None else None
        right.errorbar(1, average, yerr=error,
                       marker="D", color=COLORS["qlora"], capsize=3, markersize=4, linewidth=1.1)
        right.axhline(0, color="#7b848e", linewidth=.7)
        right.set_xlim(-.35, 1.35)
        right.margins(y=.12)
        right.set_xticks([0, 1], ["Отдельные пары", "Среднее и ДИ" if interval is not None else "Среднее"])
        save(fig, "graph_reproducibility")


def main():
    parser = argparse.ArgumentParser(description="Построение графиков LoRA и QLoRA из журналов обучения.")
    default_project = Path(__file__).resolve().parent
    parser.add_argument("project", type=Path, nargs="?", default=default_project, help="Папка бенчмарков")
    parser.add_argument("--t4", type=Path, help="Командный ZIP Tesla T4")
    parser.add_argument("--output", type=Path, help="Папка графиков")
    parser.add_argument("--warmup-steps", type=int, help="Шаги прогрева для отбора серий по размеру батча")
    args = parser.parse_args()

    project = args.project.resolve()
    output = args.output or project / "graphs"
    team = project / "Skebob_LoRA"
    config = json.loads((team / "config.json").read_text())
    batches = [load_measurements(path, number, config, sweep=True)
               for number, path in find_series(project, "batch_size")]
    benchmarks = [load_measurements(path, number, config)
                  for number, path in find_series(project, "benchmark_full")]
    batches = [data for data in batches if not data.empty]
    benchmarks = [data for data in benchmarks if not data.empty]
    if not batches and not benchmarks:
        parser.error(f"Нет завершённых пар LoRA и QLoRA в {project}")
    batch = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()
    paired_runs = pd.concat(benchmarks, ignore_index=True) if benchmarks else pd.DataFrame()
    local = paired_runs if not paired_runs.empty else batch
    check(local.gpu.nunique() == 1, "Парные серии содержат измерения разных видеокарт")
    raw_gpu = local.gpu.iloc[0]
    gpu = raw_gpu.removeprefix("NVIDIA GeForce ")
    if not batch.empty:
        warmup = args.warmup_steps
        if warmup is None:
            warmup = int(batch.warmup_steps.iloc[-1])
        selected = (batch.warmup_steps == warmup) & (batch.gpu == raw_gpu)
        if not selected.all():
            print(f"Серии с другим GPU или прогревом пропущены. Выбрано шагов прогрева: {warmup}.")
        batch = batch[selected]
    if batch.empty and paired_runs.empty:
        parser.error("В выбранных сериях нет подходящих измерений")

    t4 = pd.DataFrame()
    if args.t4:
        with ZipFile(args.t4) as archive:
            check(archive.testzip() is None, "Damaged Tesla T4 ZIP")
            t4 = pd.DataFrame([read_run(archive.read, method + "_t4", config["batch_size"], method, 0, config)
                               for method in METHODS])
            t4_table = read_csv(archive.read, "performance.csv")
            t4["source"] = args.t4.name
    elif (team / "performance.csv").is_file() and all((team / f"{method}_t4" / "run.json").is_file() for method in METHODS):
        def read_t4(name):
            return (team / name).read_bytes()

        t4 = pd.DataFrame([read_run(read_t4, method + "_t4", config["batch_size"], method, 0, config)
                           for method in METHODS])
        t4_table = read_csv(read_t4, "performance.csv")
        t4["source"] = "Skebob_LoRA"
    if not t4.empty:
        t4 = t4.assign(series=0, repeat=1, run_folder=t4.method + "_t4")
        check(set(t4.gpu) == {"Tesla T4"}, "Wrong GPU in the Tesla T4 source")
        t4_metrics = ["steps", "training_seconds", "peak_vram_mib", "peak_reserved_mib"]
        check(len(t4_table) == 2 and set(t4_table.gpu) == {"Tesla T4"} and set(t4_table.method) == set(METHODS)
              and np.allclose(t4_table.set_index("method").loc[list(METHODS), t4_metrics],
                              t4.set_index("method").loc[list(METHODS), t4_metrics], rtol=1e-12, atol=1e-12),
              "Tesla T4 performance.csv disagrees with run.json")
    all_runs = pd.concat([batch, paired_runs, t4], ignore_index=True)
    check(all_runs[["base_sha256", "input_sha256"]].drop_duplicates().shape[0] == 1,
          "Different base model or training inputs across series")
    if (pd.concat([batch, paired_runs]).groupby("method").versions.nunique() > 1).any():
        print("Версии пакетов различаются между замерами. См. model.json соответствующих серий.")

    batch_stats = batch_comparison = gpu_stats = paired = delta = interval = None
    if not batch.empty:
        batch_stats = summarize(batch, ["batch_size", "method"])
        batch_pairs = batch.pivot(index=["batch_size", "series", "repeat"], columns="method", values="training_seconds")
        batch_pairs["slowdown_pct"] = (batch_pairs.qlora / batch_pairs.lora - 1) * 100
        batch_comparison = batch_pairs.groupby("batch_size").slowdown_pct.agg(["mean", "std"]).rename(
            columns={"mean": "paired_slowdown_mean_pct", "std": "paired_slowdown_sd_pct"}
        )
        memory = batch_stats.pivot(index="batch_size", columns="method", values="peak_vram_mib_mean")
        batch_comparison["saving_pct"] = (1 - memory.qlora / memory.lora) * 100
    if not paired_runs.empty:
        paired = paired_runs.pivot(index=["series", "repeat"], columns="method", values="training_seconds")
        paired["difference_seconds"] = paired.qlora - paired.lora
        delta = paired.difference_seconds.to_numpy()
        if len(delta) >= 2:
            error = stats.sem(delta)
            interval = (delta.mean(), delta.mean())
            if error > 0:
                interval = stats.t.interval(.95, df=len(delta) - 1, loc=delta.mean(), scale=error)
        if not t4.empty and gpu != "Tesla T4":
            gpu_runs = pd.concat([t4, paired_runs], ignore_index=True).replace({"gpu": {raw_gpu: gpu}})
            gpu_stats = summarize(gpu_runs, ["gpu", "method"])

    make_plots(output, batch_stats, batch_comparison, gpu_stats, paired, delta, interval, gpu,
               config["train_examples"] * config["epochs"] * config["targets_per_example"], config["batch_size"])
    for data, name in ((batch_stats, "graph_vram"), (batch_stats, "graph_performance"),
                       (gpu_stats, "graph_gpu_comparison"), (paired, "graph_reproducibility")):
        if data is None:
            for extension in ("png", "svg", "pdf"):
                (output / name / f"{name}.{extension}").unlink(missing_ok=True)
    print(f"Графики: {output.resolve()}")
    print(f"Замеров по размеру батча: {len(batch)}. Пар без прогрева: {len(paired_runs) // 2}.")


if __name__ == "__main__":
    main()
