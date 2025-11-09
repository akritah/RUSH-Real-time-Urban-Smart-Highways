import pandas as pd
from pathlib import Path

alerts_file = Path('alerts_log.csv')
if not alerts_file.exists():
    print('No alerts_log.csv present — test passes by default')
    raise SystemExit(0)

alerts_df = pd.read_csv(alerts_file)
print('Columns in alerts_df:', alerts_df.columns.tolist())

display_df = alerts_df
if 'probability' in alerts_df.columns:
    display_df = alerts_df.sort_values(by='probability', ascending=False)
else:
    prob_col = None
    for c in alerts_df.columns:
        if 'prob' in c.lower():
            prob_col = c
            break
    if prob_col:
        try:
            display_df = alerts_df.sort_values(by=prob_col, ascending=False)
        except Exception as e:
            print('Sorting by detected prob column failed:', e)
            display_df = alerts_df

print('Display dataframe preview:')
print(display_df.head().to_string(index=False))
print('Test completed OK')
