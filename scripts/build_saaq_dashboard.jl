#!/usr/bin/env julia
# build_saaq_dashboard.jl
# Read normalized CSV tables from <normalized_dir> and emit a static
# HTML dashboard + summary.md under <report_dir>/.

using Pkg
if abspath(PROGRAM_FILE) == @__FILE__
    Pkg.activate(joinpath(@__DIR__, ".."))
end

import Surrogate_Viz as SV
using CSV
using DataFrames
import Dates

const SVIZ_CONDITIONS = sort([c for c in keys(SV.CONDITION_LABELS) if startswith(c, "sviz_")])

function first_label(row, columns; default="")
    for column in columns
        value = get(row, column, missing)
        if value isa AbstractString && !isempty(value)
            return String(value)
        end
    end
    return default
end

# Prompt profiles have no intrinsic baseline. Count runs per profile, keeping
# measured and fabricated telemetry separate even for the same model.
function compute_heatmap_data(runs_df)
    counts = Dict{Tuple{String,String},Dict{String,Int}}()
    for row in eachrow(runs_df)
        # The bundle normalizer preserves a manifest's condition as extra_condition.
        profile = first_label(row, (:condition, :extra_condition, :prompt_profile))
        condition = startswith(profile, "sviz_") ? profile : "sviz_$(profile)"
        condition in SVIZ_CONDITIONS || continue

        model = first_label(row, (:model_slug, :model_family); default="Unknown")
        provenance = SV.telemetry_provenance(get(row, :telemetry_source, missing))
        cells = get!(counts, (model, provenance), Dict{String,Int}())
        cells[condition] = get(cells, condition, 0) + 1
    end
    return counts
end

function build_heatmap_panel(counts)
    isempty(counts) && return ""
    peak = maximum(maximum(values(cells)) for cells in values(counts))
    buf = IOBuffer()
    write(buf, """
    <div class="panel">
    <div class="panel-header">Run counts by prompt profile (all statuses)</div>
    <div class="panel-body">
    <table class="heatmap-table"><thead><tr><th>Model</th><th>Telemetry provenance</th>
    """)
    for condition in SVIZ_CONDITIONS
        write(buf, "<th title='$(html_escape(condition))'>$(html_escape(SV.pretty_condition(condition)))</th>")
    end
    write(buf, "</tr></thead><tbody>")
    for key in sort(collect(keys(counts)))
        model, provenance = key
        write(buf, "<tr><td>$(html_escape(SV.pretty_model(model)))</td><td>$(html_escape(provenance))</td>")
        for condition in SVIZ_CONDITIONS
            n = get(counts[key], condition, 0)
            opacity = round(0.45 * n / peak; digits=3)
            write(buf, "<td class='hm-cell' style='background:rgba(37,99,235,$(opacity))'>$(n)</td>")
        end
        write(buf, "</tr>")
    end
    write(buf, "</tbody></table></div></div>")
    return String(take!(buf))
end

function html_escape(s)
    s = replace(string(s), "&" => "&amp;")
    s = replace(s, "<" => "&lt;")
    s = replace(s, ">" => "&gt;")
    s = replace(s, "\"" => "&quot;")
    s = replace(s, "'" => "&#39;")
    return s
end

# Neutralizes the three characters that break a single-line GFM table cell
# wrapped in a code span: a bare `|` splits the row into extra columns, a
# newline starts a new row, and a backtick terminates the code span early.
# Untrusted upstream manifest values (e.g. telemetry_source) can contain any
# of these and are rendered inside `...` cells in build_summary_md.
function md_cell_escape(s)
    s = replace(string(s), "|" => "\\|")
    s = replace(s, "`" => "'")
    s = replace(s, "\r\n" => " ")
    s = replace(s, "\n" => " ")
    s = replace(s, "\r" => " ")
    return s
end

function fmt_val(v)
    if ismissing(v) || v === missing
        return "&mdash;"
    elseif v === nothing
        return "&mdash;"
    elseif v isa Real
        return string(round(Float64(v), digits=4))
    else
        return string(v)
    end
end

function build_dashboard_html(runs_df, metrics_df, warnings_df; date_label, heatmap_data=compute_heatmap_data(runs_df))
    buf = IOBuffer()
    write(buf, """
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SAAQ Bundle Report — $(date_label)</title>
    <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 13px; color: #222; background: #f7f7f7; }
    .container { max-width: 1400px; margin: 0 auto; padding: 24px; }
    h1 { font-size: 22px; font-weight: 600; color: #111; margin-bottom: 4px; }
    .subtitle { color: #666; font-size: 12px; margin-bottom: 24px; }
    .panel { background: #fff; border: 1px solid #e0e0e0; border-radius: 6px; margin-bottom: 20px; }
    .panel-header { padding: 12px 16px; border-bottom: 1px solid #e0e0e0; font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; color: #555; background: #fafafa; border-radius: 6px 6px 0 0; }
    .panel-body { padding: 16px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th { text-align: left; padding: 6px 10px; background: #f0f0f0; border-bottom: 2px solid #ddd; font-weight: 600; color: #333; white-space: nowrap; }
    td { padding: 6px 10px; border-bottom: 1px solid #eee; vertical-align: top; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #f9f9f9; }
    .status-real    { color: #1a7f37; font-weight: 600; }
    .status-synthetic { color: #6a7fe8; font-weight: 600; }
    .status-skipped  { color: #9a6700; }
    .status-failed   { color: #cf222e; font-weight: 600; }
    .badge { display: inline-block; padding: 2px 6px; border-radius: 10px; font-size: 11px; font-weight: 600; }
    .badge-real    { background: #dafbe1; color: #1a7f37; }
    .badge-synthetic { background: #e8edff; color: #4c56b8; }
    .badge-skipped  { background: #fff8c5; color: #9a6700; }
    .badge-failed   { background: #ffebe9; color: #cf222e; }
    /* Telemetry provenance — deliberately distinct from the run_status badges
       above, because they answer different questions. Fabricated telemetry is
       styled to be hard to miss next to a green "real" run status. */
    .prov-measured           { background: #dafbe1; color: #1a7f37; }
    .prov-synthetic          { background: #fff1e5; color: #bc4c00; }
    .prov-synthetic_fallback { background: #ffebe9; color: #cf222e; border: 1px solid #cf222e; }
    .prov-unknown            { background: #eaeef2; color: #57606a; }
    .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .card { background: #fff; border: 1px solid #e0e0e0; border-radius: 6px; padding: 14px 16px; }
    .card-label { font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #888; margin-bottom: 4px; }
    .card-value { font-size: 24px; font-weight: 700; color: #111; }
    .card-sub { font-size: 11px; color: #888; margin-top: 2px; }
    .col-model   { min-width: 140px; }
    .col-status  { min-width: 90px; }
    .col-rule    { min-width: 130px; }
    .col-telemetry { min-width: 140px; }
    .col-repeat  { min-width: 70px; text-align: center; }
    .col-ticks   { min-width: 70px; text-align: right; }
    .col-metrics { min-width: 80px; text-align: center; }
    .col-warn    { min-width: 60px; text-align: center; }
    .heatmap-table th[title], .hm-cell { text-align: center; }
    .hm-cell { border: 1px solid #fff; font-variant-numeric: tabular-nums; }
    </style>
    </head>
    <body>
    <div class="container">
    <h1>SAAQ Experiment Bundle Report</h1>
    <div class="subtitle">Generated: $(date_label)</div>
    """)

    n_runs = nrow(runs_df)
    n_real = count(isequal("real"), runs_df.run_status)
    n_synth = count(isequal("synthetic"), runs_df.run_status)
    n_skipped = count(isequal("skipped"), runs_df.run_status)
    n_failed = count(isequal("failed"), runs_df.run_status)
    n_warnings = nrow(warnings_df)

    # Telemetry provenance is a *different axis* from run_status. run_status
    # says the run completed; provenance says whether its numbers were measured
    # or synthesised. A run can be `completed` (run_status == real) with
    # `telemetry_source == synthetic_fallback`, and reporting only run_status
    # presents fabricated telemetry as measurement.
    #
    # Re-derived from the raw telemetry_source column via SV.telemetry_provenance
    # rather than trusting a pre-computed :telemetry_provenance column. This
    # table is read from a CSV on disk (runs_table.csv), which can be legacy,
    # hand-edited, or produced by a normalizer version older than this
    # classifier — re-deriving from the one raw field makes the classification
    # correct regardless of what (if anything) that column already says, and
    # SV.telemetry_provenance already treats `missing`/absent/unrecognised
    # values as "unknown" rather than throwing or silently miscounting.
    provenance = hasproperty(runs_df, :telemetry_source) ?
        [SV.telemetry_provenance(v) for v in runs_df.telemetry_source] :
        fill("unknown", n_runs)
    n_measured = count(isequal("measured"), provenance)
    n_fabricated = count(p -> p in ("synthetic", "synthetic_fallback"), provenance)
    n_fallback = count(isequal("synthetic_fallback"), provenance)
    # Runs whose telemetry_source is absent or unrecognised. Counted and shown
    # explicitly: measured + fabricated + unverified must reconcile to the run
    # total, or a legacy/unfamiliar source would vanish from the breakdown and
    # the "of N" denominator would silently overstate what was accounted for.
    #
    # This is now an invariant by construction — telemetry_provenance always
    # returns one of exactly these four strings for any input — rather than a
    # runtime check on unclean external data, so a plain error() (naming the
    # actual counts) is more useful here than @assert if it ever did fire.
    n_unverified = count(isequal("unknown"), provenance)
    n_measured + n_fabricated + n_unverified == n_runs || error(
        "build_saaq_dashboard.jl: telemetry provenance counts do not reconcile " *
        "(measured=$(n_measured) + fabricated=$(n_fabricated) + unverified=$(n_unverified) " *
        "!= total=$(n_runs)). This should not be possible — telemetry_provenance " *
        "is total over its input type; please report this as a bug.",
    )

    write(buf, """
    <div class="summary-cards">
      <div class="card">
        <div class="card-label">Total Runs</div>
        <div class="card-value">$(n_runs)</div>
        <div class="card-sub">ingested bundles</div>
      </div>
      <div class="card">
        <div class="card-label">Real</div>
        <div class="card-value" style="color:#1a7f37">$(n_real)</div>
        <div class="card-sub">completed</div>
      </div>
      <div class="card">
        <div class="card-label">Synthetic</div>
        <div class="card-value" style="color:#4c56b8">$(n_synth)</div>
        <div class="card-sub">fixture runs</div>
      </div>
      <div class="card">
        <div class="card-label">Measured Telemetry</div>
        <div class="card-value" style="color:#1a7f37">$(n_measured)</div>
        <div class="card-sub">of $(n_runs) &middot; $(n_fabricated) fabricated$(n_fallback > 0 ? " (" * string(n_fallback) * " fallback)" : "")$(n_unverified > 0 ? " &middot; " * string(n_unverified) * " unverified" : "")</div>
      </div>
      <div class="card">
        <div class="card-label">Skipped</div>
        <div class="card-value" style="color:#9a6700">$(n_skipped)</div>
        <div class="card-sub">incomplete</div>
      </div>
      <div class="card">
        <div class="card-label">Failed</div>
        <div class="card-value" style="color:#cf222e">$(n_failed)</div>
        <div class="card-sub">errors</div>
      </div>
      <div class="card">
        <div class="card-label">Warnings</div>
        <div class="card-value">$(n_warnings)</div>
        <div class="card-sub">recorded</div>
      </div>
    </div>
    """)

    write(buf, """
    <div class="panel">
    <div class="panel-header">Run Summary</div>
    <div class="panel-body">
    <table>
    <thead>
    <tr>
      <th class="col-model">Run ID</th>
      <th class="col-status">Status</th>
      <th class="col-model">Model Family</th>
      <th class="col-rule">SAAQ Rule</th>
      <th class="col-telemetry">Telemetry Source</th>
      <th class="col-repeat">Repeat</th>
      <th class="col-ticks">Ticks</th>
      <th class="col-metrics">Metrics</th>
      <th class="col-warn">Warnings</th>
    </tr>
    </thead>
    <tbody>
    """)

    for row in eachrow(runs_df)
        run_id = string(row.run_id)
        status = string(row.run_status)
        status_class = "badge-$(status)"

        run_metrics = filter(:run_id => ==(run_id), metrics_df)
        n_run_metrics = nrow(run_metrics)
        n_row_warnings = count(isequal(run_id), warnings_df.run_id)

        write(buf, "<tr>")
        write(buf, "<td><code>$(run_id)</code></td>")
        write(buf, "<td><span class='badge $(status_class)'>$(status)</span></td>")
        write(buf, "<td>$(fmt_val(row.model_family))</td>")
        write(buf, "<td><code>$(fmt_val(row.saaq_formula_version))</code></td>")
        # Mark the telemetry source with its provenance. A bare `csv_*` string
        # tells a reader nothing about whether the producer actually found that
        # CSV or silently fell back to synthesising the data.
        #
        # Re-derived from the raw value via SV.telemetry_provenance, same as
        # the summary card above and for the same reason — this table is
        # loaded from a CSV, not guaranteed to carry an up-to-date
        # :telemetry_provenance column of its own.
        #
        # Resolved once via hasproperty, matching the aggregate card's guard
        # above: a DataFrameRow throws ArgumentError on a missing *column*
        # (not just a missing value in a present one), so `runs_table.csv`
        # with no telemetry_source column at all would otherwise crash every
        # row here instead of falling through to "unknown".
        telemetry_source = hasproperty(row, :telemetry_source) ? row.telemetry_source : missing
        prov = SV.telemetry_provenance(telemetry_source)
        prov_label = prov == "measured" ? "measured" :
                     prov == "synthetic" ? "SYNTHETIC" :
                     prov == "synthetic_fallback" ? "SYNTHETIC FALLBACK" : "UNVERIFIED"
        # telemetry_source comes from an upstream manifest, so it is untrusted
        # input to this generated page and must be escaped. `prov` is escaped
        # too since it reaches a class attribute; it is drawn from a fixed set
        # today, but escaping costs nothing and keeps the attribute safe if the
        # classifier ever passes a value through.
        #
        # fmt_val's missing/nothing case returns the literal &mdash; entity,
        # which html_escape(fmt_val(...)) would then escape a second time
        # (the "&" becomes "&amp;", so "&mdash;" renders as the literal text
        # "&mdash;" instead of an em dash). Escape the raw value first and
        # only substitute the placeholder for genuinely absent values, so the
        # entity is never round-tripped through html_escape.
        telemetry_html = (telemetry_source === missing || telemetry_source === nothing) ?
            "&mdash;" : html_escape(string(telemetry_source))
        write(buf, "<td><code>$(telemetry_html)</code> ")
        write(buf, "<span class='badge prov-$(html_escape(prov))'>$(html_escape(prov_label))</span></td>")
        write(buf, "<td class='col-repeat'>$(fmt_val(row.repeat_idx)) / $(fmt_val(row.repeat_count))</td>")
        write(buf, "<td class='col-ticks'>$(fmt_val(row.ticks_effective))</td>")
        write(buf, "<td class='col-metrics'>$(n_run_metrics)</td>")
        write(buf, "<td class='col-warn'>$(n_row_warnings)</td>")
        write(buf, "</tr>\n")
    end

    write(buf, """
    </tbody>
    </table>
    </div>
    </div>
    """)
    write(buf, build_heatmap_panel(heatmap_data))
    if nrow(warnings_df) > 0
        write(buf, """
        <div class="panel">
        <div class="panel-header">Warnings</div>
        <div class="panel-body">
        <table>
        <thead>
        <tr>
          <th>Run ID</th>
          <th>Category</th>
          <th>Message</th>
          <th>Severity</th>
          <th>Tensor</th>
        </tr>
        </thead>
        <tbody>
        """)
        for row in eachrow(warnings_df)
            write(buf, "<tr>")
            write(buf, "<td><code>$(html_escape(row.run_id))</code></td>")
            for value in (row.warning_category, row.warning_message, row.severity, get(row, :tensor_name, missing))
                write(buf, "<td>$(html_escape(coalesce(value, "—")))</td>")
            end
            write(buf, "</tr>\n")
        end
        write(buf, "</tbody></table></div></div>\n")
    end

    write(buf, """
    </div>
    </body>
    </html>
    """)
    return String(take!(buf))
end

function build_summary_md(runs_df, metrics_df, warnings_df; date_label)
    buf = IOBuffer()
    write(buf, "# SAAQ Experiment Bundle Report\n\n")
    write(buf, "**Generated:** $(date_label)\n\n\n")

    write(buf, "## Run Overview\n\n")
    write(buf, "| Run ID | Status | Model Family | SAAQ Rule | Telemetry | Repeat | Ticks | Metrics | Warnings |\n")
    write(buf, "|---|---|---|---|---|---|---|---|---|\n")
    for row in eachrow(runs_df)
        run_id = string(row.run_id)
        n_run_metrics = count(isequal(run_id), metrics_df.run_id)
        n_warns = count(isequal(run_id), warnings_df.run_id)
        # Same missing-column guard as the HTML row renderer above: a
        # DataFrameRow throws ArgumentError on a column that isn't present at
        # all (not just a missing value in one that is), so a legacy
        # runs_table.csv with no telemetry_source column would otherwise crash
        # markdown generation too.
        telemetry_source = hasproperty(row, :telemetry_source) ? row.telemetry_source : missing
        # An absent value must read as "no source recorded" rather than the
        # literal word "missing" — matching how the HTML table shows an em
        # dash for the same case. A present value comes from an upstream
        # manifest, so it is untrusted and must be neutralized against
        # breaking the table cell it is interpolated into below (see
        # md_cell_escape).
        telemetry_display = (telemetry_source === missing || telemetry_source === nothing) ?
            "—" : md_cell_escape(telemetry_source)
        write(buf, "| `$(row.run_id)` | $(row.run_status) | $(row.model_family) | `$(row.saaq_formula_version)` | `$(telemetry_display)` | $(row.repeat_idx)/$(row.repeat_count) | $(row.ticks_effective) | $(n_run_metrics) | $(n_warns) |\n")
    end
    write(buf, "\n")

    if nrow(warnings_df) > 0
        write(buf, "## Warnings\n\n")
        write(buf, "| Run ID | Category | Message | Severity | Tensor |\n")
        write(buf, "|---|---|---|---|---|\n")
        for row in eachrow(warnings_df)
            fields = (row.run_id, row.warning_category, row.warning_message, row.severity, get(row, :tensor_name, missing))
            cells = [md_cell_escape(coalesce(value, "—")) for value in fields]
            write(buf, "| `", join(cells, "` | `"), "` |\n")
        end
        write(buf, "\n")
    end

    return String(take!(buf))
end

function main(args=ARGS)
    if length(args) < 2
        println(stderr, "Usage: julia --project=. scripts/build_saaq_dashboard.jl <normalized_dir> <report_dir>")
        println(stderr, "")
        println(stderr, "  Reads runs_table.csv, metrics_table.csv, warnings_table.csv from <normalized_dir>,")
        println(stderr, "  generates dashboard.html + summary.md under <report_dir>/<date_label>/.")
        exit(1)
    end

    normalized_dir = args[1]
    report_dir = args[2]

    if !isdir(normalized_dir)
        println(stderr, "Error: normalized directory not found: $(normalized_dir)")
        exit(1)
    end

    runs_path = joinpath(normalized_dir, "runs_table.csv")
    metrics_path = joinpath(normalized_dir, "metrics_table.csv")
    warnings_path = joinpath(normalized_dir, "warnings_table.csv")

    if !isfile(runs_path)
        println(stderr, "Error: runs_table.csv not found at $(runs_path)")
        exit(1)
    end

    # Read display values verbatim. Independent inference can turn an ID such
    # as "001" into 1 in one table and leave it as text in the others.
    runs_df = CSV.read(runs_path, DataFrame; types=String)
    metrics_df = isfile(metrics_path) ? CSV.read(metrics_path, DataFrame; types=String) :
        DataFrame(run_id=String[], metric_name=String[], metric_value=Any[], metric_category=String[])
    warnings_df = isfile(warnings_path) ? CSV.read(warnings_path, DataFrame; types=String) :
        DataFrame(run_id=String[], warning_category=String[], warning_message=String[], tensor_name=Union{String,Missing}[], severity=String[])

    date_label = Dates.format(Dates.today(), "yyyy-mm-dd")
    out_dir = joinpath(report_dir, date_label)
    mkpath(out_dir)

    dashboard_html = build_dashboard_html(runs_df, metrics_df, warnings_df; date_label)
    summary_md = build_summary_md(runs_df, metrics_df, warnings_df; date_label)

    dashboard_path = joinpath(out_dir, "dashboard.html")
    summary_path = joinpath(out_dir, "summary.md")

    open(dashboard_path, "w") do f
        write(f, dashboard_html)
    end
    open(summary_path, "w") do f
        write(f, summary_md)
    end

    cp(runs_path, joinpath(out_dir, "runs_table.csv"), force=true)
    if isfile(metrics_path)
        cp(metrics_path, joinpath(out_dir, "metrics_table.csv"), force=true)
    end
    if isfile(warnings_path)
        cp(warnings_path, joinpath(out_dir, "warnings_table.csv"), force=true)
    end

    println("✓ Dashboard written to: $(out_dir)/")
    println("  dashboard.html")
    println("  summary.md")
    println("  runs_table.csv (copied)")
    println("  metrics_table.csv (copied)")
    println("  warnings_table.csv (copied)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
