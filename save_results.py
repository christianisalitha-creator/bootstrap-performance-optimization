import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save_results(c,df,validation,summary,out):
    df.to_csv(out/'benchmark_results.csv',index=False)
    validation.to_csv(out/'validation_results.csv',index=False)
    (out/'summary.json').write_text(json.dumps({'configuration':c,'results':summary},indent=4),encoding='utf-8')
    fig,ax=plt.subplots()
    ax.bar(df.method,df.median_s)
    ax.set(ylabel='Median runtime (seconds)',title=c['experiment_id']+' Runtime comparison')
    fig.tight_layout()
    fig.savefig(out/'runtime_comparison.png',dpi=150)
    plt.close(fig)
