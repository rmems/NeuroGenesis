# Shared by the two historical comparison drivers. Each supplies its campaign,
# model checks and script name. Use the same predicates for selection and diagnostics.
using TOML

const SELECTED_RUNS_PATH = joinpath(REPO_ROOT, "data", "selected_runs.toml")
const TEMPLATE_PATH = joinpath(@__DIR__, "selected_runs.template.toml")
const TELEMETRY_SOURCE = "csv_re4_path_tracing_telemetry"
const RULE = "SaaqV1_5SqrtRate"

comparison_manifest(path=SELECTED_RUNS_PATH) = isfile(path) ? path : TEMPLATE_PATH

function load_selected_runs(path::AbstractString)
    manifest = TOML.parsefile(path)
    runs = get(manifest, "runs", nothing)
    runs isa Vector || error("Expected [[runs]] entries in $(path)")
    return runs
end

function comparison_checks(repeat_idx)
    return [
        ("blessed", "true", r -> get(r, "blessed", false) === true),
        ("campaign", CAMPAIGN, r -> get(r, "campaign", nothing) == CAMPAIGN),
        MODEL_CHECKS...,
        ("condition", "baseline or treatment", r -> get(r, "condition", nothing) in ("baseline", "treatment")),
        ("telemetry_source", TELEMETRY_SOURCE, r -> get(r, "telemetry_source", nothing) == TELEMETRY_SOURCE),
        ("rule", RULE, r -> get(r, "rule", nothing) == RULE),
        ("repeat_idx", string(repeat_idx), r -> get(r, "repeat_idx", nothing) == repeat_idx),
    ]
end

function matching_runs(runs, repeat_idx)
    checks = comparison_checks(repeat_idx)
    return filter(r -> all(pred(r) for (_, _, pred) in checks), runs)
end

"""Explain a failed selection with independent match counts and observed values."""
function no_match_report(runs::AbstractVector, repeat_idx::Int; manifest_path=SELECTED_RUNS_PATH)
    n = length(runs)
    observed(key) = sort(unique(string(get(r, key, "<absent>")) for r in runs))
    checks = comparison_checks(repeat_idx)
    lines = String[
        "$(SCRIPT_NAME): no blessed runs matched.",
        "  Manifest: $(manifest_path) ($(n) runs)",
    ]
    if manifest_path == TEMPLATE_PATH
        push!(lines, "  Using the committed template for diagnostics only. " *
                     "Supply a local $(SELECTED_RUNS_PATH) with historical pairs to compare.")
    end
    push!(lines, "  Per-criterion match counts (each counted independently):")
    blockers = String[]
    for (label, required, pred) in checks
        hits = count(pred, runs)
        hits == 0 && push!(blockers, label)
        marker = hits == 0 ? "  <- blocks everything" : ""
        push!(lines, "    $(rpad(label, 17)) == $(rpad(required, 31)) $(lpad(hits, 3)) match$(marker)")
        if hits == 0
            push!(lines, "      observed: $(observed(label))")
        end
    end

    push!(lines, "  Blocking criteria: $(isempty(blockers) ? "none individually — no single run satisfies all at once" : join(blockers, ", "))")

    # Only suggest a repeat index when the other predicates hold on a single run.
    others = [pred for (label, _, pred) in checks if label != "repeat_idx"]
    satisfying_others = filter(r -> all(p -> p(r), others), runs)

    if "condition" in blockers && any(c -> startswith(c, "sviz_"), observed("condition"))
        push!(lines, "  These sviz_* prompt profiles have no historical baseline/treatment pair.")
    elseif blockers == ["repeat_idx"] && !isempty(satisfying_others)
        available = sort(unique(r["repeat_idx"] for r in satisfying_others if get(r, "repeat_idx", nothing) isa Integer))
        push!(lines,
            "  Only repeat_idx blocked, and $(length(satisfying_others)) run(s) satisfy every " *
            "other criterion. Available repeat_idx among those runs: " *
            "$(isempty(available) ? "none with an integer repeat_idx" : string(available)).")
    elseif isempty(satisfying_others) && (isempty(blockers) || blockers == ["repeat_idx"])
        # Covers the case where repeat_idx looks like the lone blocker but the
        # remaining criteria are only individually satisfiable.
        push!(lines,
            "  No single run satisfies the other criteria together, so the counts above " *
            "are individually satisfiable but jointly unsatisfiable — changing repeat_idx " *
            "alone will not help.")
    end

    return join(lines, "\n")
end
