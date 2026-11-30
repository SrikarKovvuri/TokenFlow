"""Publish compact tables and a throughput/latency figure from audited HPC runs."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from audit_hpc_tp import audit
from summarize_hpc_tp import join


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def publish(campaign, output):
    output.mkdir(parents=True,exist_ok=True)
    reports=[]
    accepted={}
    for path in sorted((campaign/"results").glob("*/worker.json")):
        report=audit(path.parent)
        reports.append(report)
        if report["complete"]:
            accepted[report["tp"],report["cap"]]=path.parent
    (output/"audit.json").write_text(json.dumps(reports,indent=2)+"\n",encoding="utf-8")
    if not accepted:
        return
    device_rows=[]
    trials=[]
    for folder in accepted.values():
        per_cell=defaultdict(list)
        for row in join(folder):
            device_rows.append(row)
            per_cell[row["trial"],row["concurrency"]].append(row)
        for devices in per_cell.values():
            row=devices[0]
            item={k:row[k] for k in ("controller","gpu_job","tp","sequence_cap","trial","concurrency",
                  "requests","output_tokens","output_tokens_per_second","output_tok_s_per_gpu","p95_latency_s",
                  "p50_ttft_s","p50_tpot_s","running_peak","waiting_peak","kv_fraction_peak","start_epoch","end_epoch")}
            item["successes"]=row.get("successes",row["requests"])
            item["failures"]=row.get("failures",0)
            item["mean_device_busy_pct"]=statistics.mean(d["gpu_util_pct_mean"] for d in devices)
            covered=sum(d["gpu_observed_s"] for d in devices)
            item["idle_gpu_seconds"]=sum(d["gpu_idle_est_s"] or 0 for d in devices)
            item["estimated_idle_pct"]=100*item["idle_gpu_seconds"]/covered if covered else None
            item["minimum_gpu_coverage"]=min(d["gpu_coverage_fraction"] for d in devices)
            trials.append(item)
    save_csv(output/"per-device.csv",device_rows)
    save_csv(output/"trials.csv",trials)
    groups=defaultdict(list)
    for item in trials:
        groups[item["sequence_cap"],item["tp"],item["concurrency"]].append(item)
    aggregates=[]
    for (cap,tp,c),items in sorted(groups.items()):
        summary=dict(sequence_cap=cap,tp=tp,concurrency=c,trials=len(items),
                     offered=sum(r["requests"] for r in items),failures=sum(r["failures"] for r in items))
        for key in ("output_tokens_per_second","output_tok_s_per_gpu","p95_latency_s","p50_ttft_s",
                    "p50_tpot_s","mean_device_busy_pct","estimated_idle_pct","kv_fraction_peak","running_peak","waiting_peak"):
            values=[r[key] for r in items if r[key] is not None]
            if values:
                summary.update({key+"_median":statistics.median(values),key+"_min":min(values),key+"_max":max(values)})
        aggregates.append(summary)
    save_csv(output/"comparison.csv",aggregates)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),layout="constrained")
    colors={1:"#374151",2:"#2864ad",4:"#d26419",8:"#13815d"}
    for col,cap in enumerate((16,64)):
        for ax,key,label in [(axes[0,col],"output_tokens_per_second","Output tokens / second"),
                             (axes[1,col],"p95_latency_s","Client p95 latency (seconds)")]:
            for tp in colors:
                data=[r for r in aggregates if r["sequence_cap"]==cap and r["tp"]==tp]
                if not data: continue
                x=[r["concurrency"] for r in data]
                mid=[r[key+"_median"] for r in data]
                ax.fill_between(x,[r[key+"_min"] for r in data],[r[key+"_max"] for r in data],
                                color=colors[tp],alpha=.13)
                ax.plot(x,mid,marker="o",label=f"TP={tp}",color=colors[tp])
            ax.set_xscale("log",base=2)
            ticks=[c for c in (1,2,4,8,16,32,64) if c<=cap]
            ax.set_xticks(ticks,labels=[str(c) for c in ticks])
            ax.set_ylabel(label)
            ax.grid(axis="y",alpha=.22)
            ax.set_ylim(bottom=0)
            if ax.lines: ax.legend(frameon=False)
        axes[0,col].set_title(f"Engine sequence limit {cap}")
        axes[1,col].set_xlabel("Client concurrency")
    fig.suptitle("Qwen 14B on RTX A6000 GPUs\nMedian and range of three measured trials per point")
    fig.savefig(output/"scaling.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    publish(args.campaign,args.output)
