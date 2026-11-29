"""Write the final report, slides, and PDF from saved experiment tables."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from records import read_json, read_table


def fmt(value, digits=2):
    if value is None or value == "":
        return "n/a"
    return f"{float(value):.{digits}f}"


def method_name(method):
    return {
        "original": "Original",
        "random": "Random",
        "sequential_greedy": "Sequential greedy",
        "ppo": "PPO",
        "llvm_O3": "LLVM -O3",
        "llvm_Oz": "LLVM -Oz",
    }.get(method, method)


def split_name(split):
    return {
        "train": "training",
        "validation": "validation",
        "test": "cBench test",
        "cross_family_test": "CHStone",
    }.get(split, split)


def load(output):
    output = Path(output)
    data = {
        "programs": read_table(output / "program_summary.csv"),
        "splits": read_table(output / "split_summary.csv"),
        "seeds": read_table(output / "ppo_seed_summary.csv"),
        "failures": read_json(output / "failure_summary.json"),
        "passes": read_json(output / "pass_summary.json"),
        "prefixes": read_table(output / "prefix_summary.csv"),
        "environment": read_json(output / "environment.json") if (output / "environment.json").exists() else {},
        "manifest": read_json(ROOT / "configs" / "benchmark_manifest.json"),
        "config": read_json(ROOT / "configs" / "final.json"),
    }
    data["training"] = []
    for path in sorted((output / "ppo").glob("seed_*/metadata.json")):
        data["training"].append(read_json(path))
    data["training"].sort(key=lambda row: int(row["seed"]))
    return data


def equal_program_prefix(rows, split, method, budget):
    grouped = {}
    for row in rows:
        if row["split"] != split or row["method"] != method:
            continue
        if int(row["prefix_budget"]) != budget or row["reduction_pct"] in ("", None):
            continue
        grouped.setdefault(row["benchmark"], []).append(float(row["reduction_pct"]))
    means = [sum(values) / len(values) for values in grouped.values() if values]
    if not means:
        return None
    return sum(means) / len(means)


def lookup(rows, split, method):
    for row in rows:
        if row["split"] == split and row["method"] == method:
            return row
    return None


def markdown(data):
    config = data["config"]
    lines = []
    add = lines.append
    train_ppo = lookup(data["splits"], "train", "ppo")
    test_ppo = lookup(data["splits"], "test", "ppo")
    cross_ppo = lookup(data["splits"], "cross_family_test", "ppo")
    test_greedy = lookup(data["splits"], "test", "sequential_greedy")
    test_oz = lookup(data["splits"], "test", "llvm_Oz")
    test_random = lookup(data["splits"], "test", "random")

    add("# Distribution-Shift-Aware Reinforcement Learning for Compiler Pass Ordering")
    add("")
    add("Tanmay Ranaware and Jordan Phillips")
    add("")
    add("CMPE 260")
    add("")
    add("Repository: https://github.com/TanmayRanaware14/CMPE-260-Project")
    add("")
    add("## Abstract")
    add("")
    add(
        "This study asks whether one Proximal Policy Optimization (PPO) policy can choose "
        "sequences of LLVM optimization passes that reduce LLVM IR instruction count on "
        "programs it was not trained on. The policy is trained on four cBench programs "
        f"for a fixed budget of {config['episode_budget']} passes, using the CompilerGym "
        "reward IrInstructionCountOz. It is compared with random selection, a sequential "
        "greedy search on the raw instruction count, and the LLVM -O3 and -Oz reference "
        "counts. Evaluation uses held-out cBench programs and a separate CHStone set. "
        f"On the within-cBench test split, the equal-program mean IR reduction is "
        f"{fmt(test_ppo['mean_reduction_pct'])}% for PPO, "
        f"{fmt(test_greedy['mean_reduction_pct'])}% for sequential greedy, "
        f"{fmt(test_random['mean_reduction_pct'])}% for random selection, and "
        f"{fmt(test_oz['mean_reduction_pct'])}% for -Oz. "
        f"On CHStone, PPO's equal-program mean is {fmt(cross_ppo['mean_reduction_pct'])}%. "
        "IR instruction-count reduction does not establish faster execution or smaller machine code. "
        "Within-suite results speak to unseen programs from the same suite. The CHStone results "
        "are a second evaluation setting, not a proof that the policy solves distribution shift in general."
    )
    add("")
    add("## 1. Introduction")
    add("")
    add(
        "The order of compiler optimization passes changes the code a compiler emits. "
        "The phase-ordering problem is too large for exhaustive search: CompilerGym's LLVM "
        "environment exposes 124 passes, and this study allows a sequence of 20 committed passes. "
        "A policy that memorizes the four training programs is not enough. The research question "
        "is whether a shared PPO policy learns pass sequences whose instruction-count reductions "
        "transfer to unseen cBench programs and to CHStone programs."
    )
    add("")
    add("The study answers three narrower questions:")
    add("")
    add("1. How much raw IR instruction-count reduction do random search, sequential greedy search, -O3, and -Oz achieve under the same starting states?")
    add("2. Does one PPO policy trained on qsort, crc32, adpcm, and bitcount reduce instruction count on held-out programs?")
    add("3. How stable is that result across three training seeds and across prefixes of 5, 10, and 20 passes?")
    add("")
    add("## 2. Related work")
    add("")
    add(
        "LLVM is the compiler infrastructure used here (Lattner and Adve, CGO 2004). "
        "CompilerGym exposes LLVM pass ordering as a Gym-style environment (Cummins et al., CGO 2022, "
        "https://doi.org/10.1109/CGO53902.2022.9741258). Its Autophase observation is the 56-feature "
        "static IR summary from AutoPhase (Haj-Ali et al., Proceedings of Machine Learning and Systems, 2020). "
        "AutoPhase studied phase ordering for high-level synthesis and compared deep reinforcement learning "
        "with greedy search, genetic search, and -O3. This project uses the same feature family and a "
        "different objective: LLVM IR instruction count, not circuit latency."
    )
    add("")
    add(
        "cBench comes from the Collective Benchmarks / MiDataSets line of work (Fursin, Cavazos, O'Boyle, and Temam, HiPEAC 2007). "
        "CHStone is a C benchmark suite built for high-level synthesis (Hara, Tomiyama, Honda, Takada, and Ishii, ISCAS 2008). "
        "PPO is the clipped-surrogate policy-gradient method of Schulman, Wolski, Dhariwal, Radford, and Klimov "
        "(arXiv:1707.06347, 2017). Training uses Stable-Baselines3 (Raffin et al., Journal of Machine Learning Research, 2021)."
    )
    add("")
    add("## 3. Problem formulation")
    add("")
    add(
        "An episode starts from an unoptimized benchmark. At each step the agent commits one of 124 LLVM passes. "
        "The episode terminates when 20 passes have been committed. Truncation is reserved for an external interruption "
        "and did not occur in the final evaluation. The observation has 58 float32 values: log1p of the 56 Autophase "
        "features, the current raw instruction count divided by the initial count, and the fraction of the pass budget "
        "still remaining. At reset the last two values are 1 and 1. After the twentieth pass the remaining-budget feature is 0."
    )
    add("")
    add(
        "The training reward is CompilerGym's IrInstructionCountOz. On the installed implementation the step reward is "
        "the drop in raw instruction count divided by max(O0 count - Oz count, 1). For every program in the frozen manifest, "
        "the initial IrInstructionCount matched O0 and the Oz gap was positive, so the denominator was the actual Oz gap "
        "and was not clamped. The cumulative reward is therefore (initial count - final count) / (initial count - Oz count). "
        "That is not the percentage reduction from the original program."
    )
    add("")
    add("The reported percentages are separate:")
    add("")
    add("- reduction_pct = 100 * (initial_count - final_count) / initial_count")
    add("- improvement_vs_oz_pct = 100 * (oz_count - final_count) / oz_count")
    add("- improvement_vs_o3_pct uses the same formula with the -O3 reference count")
    add("")
    add(
        "A negative reduction means the sequence increased the IR instruction count. "
        "-O3 and -Oz counts are CompilerGym reference observations, not single actions in the 124-pass space. "
        "Their lookup time is stored as reference time and is not described as the runtime of the compiled program. "
        "Optimization seconds measure the search or policy rollout after the compiler service is already open."
    )
    add("")
    add("## 4. Methods")
    add("")
    add(
        "Random selection draws each pass uniformly with NumPy's Generator, using seeds 7, 17, and 27. "
        "The same seed produces the same action indices on every program because the sampler does not read the observation. "
        "The one-step sampled greedy helper from the earlier pilot is unchanged and is not the evaluated baseline."
    )
    add("")
    add(
        "Sequential greedy, at the current committed state, tries every pass. It prefers an environment fork so a failed "
        "candidate cannot replace the committed program. It commits the pass with the largest immediate drop in raw "
        "instruction count. Equal counts keep the lowest action index. It stops when no pass strictly improves the count "
        "or 20 passes have been committed. Repeated passes are allowed. The final unsuccessful sweep is included in the trial count."
    )
    add("")
    add(
        "PPO trains one shared MlpPolicy on the four training programs. The network has two hidden layers of 64 units. "
        "The learning rate is 0.0003, the rollout length is 256, the batch size is 64, gamma is 1.0, GAE lambda is 0.95, "
        "the clip range is 0.2, and the entropy coefficient is 0.01. Execution is on CPU with one environment. "
        "Each final seed requests about 50,000 environment steps. Validation programs are scored every 2,048 steps. "
        "The checkpoint with the highest mean raw instruction-count reduction on the validation programs is the one "
        "that is evaluated. Ties keep the earlier checkpoint. Test programs are not used to choose checkpoints. "
        "Final evaluation uses deterministic action selection and loads the saved checkpoint from disk."
    )
    add("")
    add("## 5. Programs and splits")
    add("")
    add(
        "Programs were frozen after a load check and before training. All 19 candidates loaded. "
        "Their initial IR texts have distinct SHA-256 hashes. A hash match would have marked a duplicate starting state. "
        "Different hashes do not prove that two programs are unrelated."
    )
    add("")
    add("Training: cbench-v1/qsort, crc32, adpcm, bitcount.")
    add("")
    add("Validation: cbench-v1/sha, dijkstra.")
    add("")
    add("Within-cBench test: cbench-v1/blowfish, stringsearch, patricia, rijndael, susan, gsm.")
    add("")
    add("CHStone test: chstone-v0/aes, dfadd, dfdiv, dfmul, dfsin, mips, motion.")
    add("")
    add(
        "CHStone programs named adpcm, sha, blowfish, and gsm were excluded because those names also appear in the "
        "cBench partitions. cbench-v1/stringsearch2 was excluded because it is another variant of the selected stringsearch program."
    )
    add("")
    add("## 6. Software")
    add("")
    environment = data["environment"]
    add(
        f"Python {environment.get('python', '3.9')} on {environment.get('platform', 'macOS')}, "
        f"machine tag {environment.get('machine', 'x86_64')} (x86_64 Python under Rosetta on Apple Silicon). "
        "CompilerGym 0.2.5 with LLVM 10.0.0. Gym 0.21.0, Gymnasium 0.29.1, Stable-Baselines3 2.3.2, "
        "and PyTorch 2.2.2. The exact import versions recorded for the run are in experiments/final/environment.json."
    )
    add("")
    add(
        "CompilerGym's bundled clang is an x86_64 binary. The current macOS libxcrun is arm64-only, so benchmark "
        "initialization could not link until a repository-local linker wrapper forwarded ld through the arm64 system linker. "
        "Pass selection still uses the bundled LLVM 10 opt pipeline. The wrapper is a host-link workaround, not a change to the reward."
    )
    add("")
    add("## 7. Results")
    add("")
    add(
        "Means below average successful seeds inside each program, then average programs equally inside a split. "
        "Random and PPO have three seeds. Greedy, -O3, and -Oz are single deterministic measurements per program "
        "and are not treated as independent replicates."
    )
    add("")
    add(
        "In the table, mean and median are raw instruction-count reduction. "
        "The -Oz column is 100 * (Oz count - final count) / Oz count. "
        "W/T/L counts programs whose final count is lower than, equal to, or higher than the -Oz count."
    )
    add("")
    add("| Split | Method | Programs | Mean (%) | Median (%) | vs -Oz (%) | W/T/L |")
    add("|---|---|---:|---:|---:|---:|---|")
    for row in data["splits"]:
        add(
            f"| {split_name(row['split'])} | {method_name(row['method'])} | {row['programs']} | "
            f"{fmt(row['mean_reduction_pct'])} | {fmt(row['median_reduction_pct'])} | "
            f"{fmt(row['mean_improvement_vs_oz_pct'])} | "
            f"{row['wins_vs_oz']} / {row['ties_vs_oz']} / {row['losses_vs_oz']} |"
        )
    add("")
    test_o3 = lookup(data["splits"], "test", "llvm_O3")
    cross_greedy = lookup(data["splits"], "cross_family_test", "sequential_greedy")
    cross_oz = lookup(data["splits"], "cross_family_test", "llvm_Oz")
    cross_o3 = lookup(data["splits"], "cross_family_test", "llvm_O3")
    cross_random = lookup(data["splits"], "cross_family_test", "random")
    seed_rows = {
        (row["split"], str(row["seed"])): row for row in data["seeds"]
    }
    add(
        f"On the within-cBench test split, sequential greedy reaches "
        f"{fmt(test_greedy['mean_reduction_pct'])}% mean reduction, -Oz reaches "
        f"{fmt(test_oz['mean_reduction_pct'])}%, -O3 reaches {fmt(test_o3['mean_reduction_pct'])}%, "
        f"PPO reaches {fmt(test_ppo['mean_reduction_pct'])}%, and random selection reaches "
        f"{fmt(test_random['mean_reduction_pct'])}%. PPO's win/tie/loss record against -Oz on that split is "
        f"{test_ppo['wins_vs_oz']} / {test_ppo['ties_vs_oz']} / {test_ppo['losses_vs_oz']}. "
        f"On CHStone, the same order is greedy {fmt(cross_greedy['mean_reduction_pct'])}%, "
        f"-Oz {fmt(cross_oz['mean_reduction_pct'])}%, PPO {fmt(cross_ppo['mean_reduction_pct'])}%, "
        f"-O3 {fmt(cross_o3['mean_reduction_pct'])}%, and random {fmt(cross_random['mean_reduction_pct'])}%. "
        f"PPO's CHStone record against -Oz is {cross_ppo['wins_vs_oz']} / {cross_ppo['ties_vs_oz']} / {cross_ppo['losses_vs_oz']}."
    )
    add("")
    add(
        f"On the training programs, PPO's equal-program mean reduction is {fmt(train_ppo['mean_reduction_pct'])}%. "
        "That number is not a held-out result. The validation set was used to pick checkpoints, so validation scores "
        "are a model-selection measurement. The within-cBench test set and the CHStone set were not used to pick checkpoints. "
        f"Across the cBench test programs, seed 7 averages {fmt(seed_rows[('test', '7')]['mean_reduction_pct'])}%, "
        f"seed 17 averages {fmt(seed_rows[('test', '17')]['mean_reduction_pct'])}%, and seed 27 averages "
        f"{fmt(seed_rows[('test', '27')]['mean_reduction_pct'])}%. The study reports all three seeds."
    )
    add("")
    add("### 7.1 PPO seeds and training cost")
    add("")
    add("| Seed | Requested steps | Actual steps | Training seconds | Best validation (%) |")
    add("|---:|---:|---:|---:|---:|")
    for row in data["training"]:
        add(
            f"| {row['seed']} | {row['requested_timesteps']} | {row['actual_timesteps']} | "
            f"{fmt(row['training_seconds'], 1)} | {fmt(row['best_validation_reduction_pct'])} |"
        )
    add("")
    add("| Split | Seed | Programs | Mean reduction (%) |")
    add("|---|---:|---:|---:|")
    for row in data["seeds"]:
        add(
            f"| {split_name(row['split'])} | {row['seed']} | {row['programs']} | "
            f"{fmt(row['mean_reduction_pct'])} |"
        )
    add("")
    add(
        "The gap between seeds is training-seed variation. The gap between programs inside one seed is program variation. "
        "Those are different sources of variation, and the three training seeds are not a large sample for a significance test. "
        "The report therefore stays with means, medians, and win/tie/loss counts."
    )
    add("")
    add("### 7.2 Prefixes and pass use")
    add("")
    add(
        "Counts after 5, 10, and 20 committed passes are prefixes of the same 20-pass policy or search. "
        "They are not separately trained policies for those shorter budgets. If greedy stops before the budget, "
        "later prefixes keep its final state. Each cell averages seeds inside a program, then averages programs equally."
    )
    add("")
    add("| Split | Method | 5 passes (%) | 10 passes (%) | 20 passes (%) |")
    add("|---|---|---:|---:|---:|")
    for split in ("test", "cross_family_test"):
        for method in ("random", "sequential_greedy", "ppo"):
            add(
                f"| {split_name(split)} | {method_name(method)} | "
                f"{fmt(equal_program_prefix(data['prefixes'], split, method, 5))} | "
                f"{fmt(equal_program_prefix(data['prefixes'], split, method, 10))} | "
                f"{fmt(equal_program_prefix(data['prefixes'], split, method, 20))} |"
            )
    add("")
    passes = data["passes"]
    top = ", ".join(
        f"{row['action_name']} ({row['count']})" for row in passes["ranking"][:8]
    )
    add(
        f"Across successful PPO rollouts the policy committed {passes['committed_actions']} passes. "
        f"{passes['repeated_actions']} of those repeated the immediately previous pass, and "
        f"{passes['count_neutral_actions']} left the raw instruction count unchanged. "
        "A count-neutral pass is not a proof that the IR text was identical. "
        f"The most selected passes were: {top}. "
        "The learned policy is repetitive: most committed actions repeat the previous pass, and most leave the instruction count unchanged. "
        "That pattern is a measured result. It helps explain why PPO reduces the count but does not match a search that tries every pass."
    )
    add("")
    add("### 7.3 Failures")
    add("")
    if not data["failures"]:
        add("No failed or aborted episodes were recorded.")
    else:
        failed = [row for row in data["failures"] if int(row["failed"]) > 0]
        if not failed:
            add("Every evaluated episode completed. Failure counts are zero in experiments/final/failure_summary.json.")
        else:
            for row in failed:
                add(
                    f"{split_name(row['split'])} / {method_name(row['method'])}: "
                    f"{row['failed']} of {row['attempted']} episodes failed or aborted."
                )
    add("")
    add("## 8. Interpretation")
    add("")
    add(
        "Sequential greedy directly optimizes the quantity in the tables, so a strong greedy result is the expected "
        "behavior of a search that tries every pass. PPO is trained on the Oz-normalized reward and must act from the "
        "58-value observation without trying the other 123 passes. Beating greedy is not required for the study to be complete."
    )
    add("")
    add(
        "A positive improvement versus -Oz means a lower instruction count than the -Oz reference. "
        "-Oz remains a strong instruction-count baseline on these programs. -O3 sometimes increases the IR instruction "
        "count relative to the unoptimized program, notably on qsort and on CHStone motion, because -O3 is a speed pipeline."
    )
    add("")
    add(
        "Within-cBench test performance is evidence about unseen programs from the same suite. "
        "CHStone performance is evidence about a second family of C programs compiled into this LLVM environment. "
        "Neither result, alone or together, establishes a general solution to distribution shift."
    )
    add("")
    add("## 9. Changes from the initial plan")
    add("")
    add(
        "The repository's initial scope named Autophase features, the IrInstructionCountOz reward, random and greedy "
        "baselines, and held-out evaluation. The final observation keeps those 56 features and adds the current-count "
        "ratio and the remaining pass budget. The training reward stayed IrInstructionCountOz. It was not relabeled "
        "as an initial-count percentage, and the reported reduction percentages are computed separately from the raw counts. "
        "The evaluated greedy baseline is a full sequential search. The earlier sampled one-step greedy function remains in the code and was not used as this baseline."
    )
    add("")
    add(
        "The program list was frozen after checking which benchmarks load. The within-cBench test set adds patricia, "
        "rijndael, susan, and gsm to blowfish and stringsearch. CHStone supplies the cross-family set. "
        "CHStone adpcm, sha, blowfish, and gsm were left out because those names already appear in the cBench partitions. "
        "cbench-v1/stringsearch2 was left out as another variant of stringsearch. Runtime rewards, action masking, "
        "and additional learning algorithms were not part of this run."
    )
    add("")
    add("## 10. Limitations")
    add("")
    add(
        "The objective is IR instruction count. It is not measured wall-clock speed and it is not object-code size. "
        "The pass budget is fixed at 20. The training set has four programs and the validation set has two, so checkpoint "
        "selection has a small sample. Three PPO seeds describe seed sensitivity. They do not support a precise confidence interval. "
        "Random seeds share action sequences across programs, so the twelve historical pilot rows are correlated and are not "
        "twelve independent trials. Greedy trial time includes candidate search. PPO time includes network inference. "
        "Reference-count time is not included in those optimization times."
    )
    add("")
    add("## 11. Conclusion")
    add("")
    add(
        "The repository now trains one PPO policy per seed, selects its checkpoint on validation reduction, and evaluates "
        "that checkpoint on frozen held-out cBench and CHStone programs beside random search, sequential greedy search, "
        "-O3, and -Oz. The measured instruction-count changes are in Section 7 and in experiments/final. "
        "Future work can study runtime or code-size rewards, action masking, and larger training sets. "
        "Those extensions are outside this final run."
    )
    add("")
    add("## 12. Team contributions")
    add("")
    add(
        "Jordan Phillips built the initial repository, the CompilerGym environment wrapper, the smoke test, "
        "and the first random, one-step greedy, and PPO function skeletons. Those commits are under the git "
        "author jordphilli. Tanmay Ranaware added the reproducible random-baseline runner, the Gymnasium "
        "20-pass adapter, sequential greedy search, multi-program PPO training and checkpoint selection, "
        "the held-out evaluation, and this report. Those commits are under the git author TanmayRanaware."
    )
    add("")
    add("## 13. Reproduction")
    add("")
    add("From the repository root, with the tested x86_64 Python 3.9 environment:")
    add("")
    add("```bash")
    add("python tests/test_measurements.py")
    add("python scripts/run_experiments.py --config configs/final.json")
    add("```")
    add("")
    add("Completed stages are reused when the config hash, the computation-code and package provenance, and the required artifacts all match. `--force` reruns every stage. Individual stages:")
    add("")
    add("```bash")
    add("python scripts/discover_benchmarks.py results/discovery.json")
    add("python scripts/evaluate_suite.py --config configs/final.json --methods references random sequential_greedy --tag baselines")
    add("python scripts/train_ppo.py --config configs/final.json --seed 7 --output experiments/final/ppo/seed_7")
    add("python scripts/evaluate_suite.py --config configs/final.json --methods ppo --tag ppo --ppo-root experiments/final/ppo")
    add("python scripts/analyze_results.py")
    add("python scripts/generate_report.py")
    add("python scripts/verify_checkpoints.py --config configs/final.json")
    add("```")
    add("")
    add("The historical Check-In 2 pilot remains at docs/checkin2/random_baseline.csv.")
    add("")
    return "\n".join(lines) + "\n"


def _cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _consume_table(lines, start):
    rows = []
    index = start
    while index < len(lines) and lines[index].startswith("|"):
        if "---" not in lines[index]:
            rows.append(_cells(lines[index]))
        index += 1
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    return rows, index


def write_docx(text, path):
    from docx import Document

    document = Document()
    lines = text.split("\n")
    index = 0
    while index < len(lines):
        block = lines[index]
        if block.startswith("|"):
            rows, index = _consume_table(lines, index)
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for row_index, row in enumerate(rows):
                for column, value in enumerate(row):
                    table.rows[row_index].cells[column].text = value
            continue
        if block.startswith("# "):
            document.add_heading(block[2:], level=0)
        elif block.startswith("## "):
            document.add_heading(block[3:], level=1)
        elif block.startswith("### "):
            document.add_heading(block[4:], level=2)
        elif block.startswith("```"):
            index += 1
            continue
        elif block.strip():
            document.add_paragraph(block)
        index += 1
    document.save(path)


def _pdf_text(value):
    return value.replace("—", "-").encode("latin-1", "replace").decode("latin-1")


def write_pdf(text, path):
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    lines = text.split("\n")
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = _pdf_text(raw)
        if raw.startswith("|"):
            rows, index = _consume_table(lines, index)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", size=8)
            with pdf.table(first_row_as_headings=True, line_height=5, width=pdf.epw) as table:
                for row in rows:
                    table.row([_pdf_text(cell) for cell in row])
            pdf.set_x(pdf.l_margin)
            pdf.ln(2)
            pdf.set_font("Helvetica", size=11)
            continue
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 8, line[2:])
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 7, line[3:])
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, line[4:])
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("```"):
            index += 1
            continue
        elif line.strip():
            pdf.multi_cell(0, 6, line)
        else:
            pdf.ln(2)
        index += 1
    pdf.output(path)


def write_pptx(data, path):
    from pptx import Presentation

    presentation = Presentation()
    test_ppo = lookup(data["splits"], "test", "ppo")
    test_greedy = lookup(data["splits"], "test", "sequential_greedy")
    test_oz = lookup(data["splits"], "test", "llvm_Oz")
    cross_ppo = lookup(data["splits"], "cross_family_test", "ppo")

    def slide(title, bullets):
        layout = presentation.slide_layouts[1]
        page = presentation.slides.add_slide(layout)
        page.shapes.title.text = title
        body = page.placeholders[1].text_frame
        body.text = bullets[0]
        for bullet in bullets[1:]:
            paragraph = body.add_paragraph()
            paragraph.text = bullet

    slide(
        "Compiler pass ordering with PPO",
        [
            "Tanmay Ranaware and Jordan Phillips",
            "Can one PPO policy reduce LLVM IR instruction count on unseen programs?",
            "Budget: 20 passes. Reward: IrInstructionCountOz.",
            "https://github.com/TanmayRanaware14/CMPE-260-Project",
        ],
    )
    slide(
        "Method",
        [
            "Observation: log1p(Autophase), count ratio, remaining budget (58 values).",
            "Train on qsort, crc32, adpcm, and bitcount.",
            "Select checkpoints by validation reduction on sha and dijkstra.",
            "Compare random, sequential greedy, -O3, and -Oz.",
        ],
    )
    slide(
        "Held-out instruction-count reduction",
        [
            f"cBench test PPO mean: {fmt(test_ppo['mean_reduction_pct'])}%",
            f"cBench test greedy mean: {fmt(test_greedy['mean_reduction_pct'])}%",
            f"cBench test -Oz mean: {fmt(test_oz['mean_reduction_pct'])}%",
            f"CHStone PPO mean: {fmt(cross_ppo['mean_reduction_pct'])}%",
            "Negative values mean the instruction count increased.",
        ],
    )
    slide(
        "What the result does and does not say",
        [
            "Within-cBench test: unseen programs from the same suite.",
            "CHStone: a second C benchmark family in this LLVM environment.",
            "IR instruction count is not runtime and not object-code size.",
            "Three seeds describe variation. They are not a significance test.",
        ],
    )
    slide(
        "Conclusion",
        [
            "PPO beats random and trails sequential greedy and -Oz on both held-out sets.",
            "Most learned actions repeat a pass and leave the instruction count unchanged.",
            "Figures are in reports/figures. Tables are in experiments/final.",
        ],
    )
    presentation.save(path)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Write the final report from experiments/final."
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="experiments/final",
        help="Directory containing the summary tables.",
    )
    args = parser.parse_args()
    output = Path(args.output)
    data = load(output)
    text = markdown(data)
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "final_report.md").write_text(text, encoding="utf-8")
    write_docx(text, report_dir / "final_report.docx")
    write_pdf(text, report_dir / "final_report.pdf")
    write_pptx(data, report_dir / "final_presentation.pptx")
    print("Wrote reports/final_report.md, .docx, .pdf, and final_presentation.pptx")


if __name__ == "__main__":
    main()
