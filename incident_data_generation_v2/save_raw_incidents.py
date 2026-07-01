"""
Save Raw Incident Records from AIDE — V2 Pipeline
===================================================
Saves raw incident summarization records for 100 customers.
Output: raw_data/<customer>/raw_incidents.json

Safety features:
- Batched fetching (50 records per call, no date chunking needed)
- 3s delay between API calls, 5s between customers
- Skip existing customers (resume-safe)
- Timeout per customer (3 minutes)
- Saves progress summary after each batch of 10 customers

Run on AIDE JupyterHub:
  python save_raw_incidents_v2.py            # Full run (all 100 customers)
  python save_raw_incidents_v2.py --test     # Test with 3 customers
  python save_raw_incidents_v2.py --batch 1  # Run batch 1 of 5 (customers 1-20)
"""

import os
import sys
import json
import time
import signal
import traceback
import pandas as pd
from datetime import datetime
from aide import AIDE


# ============================================================
# 100 CUSTOMERS — correct list from AIDE, sorted by row count
# (row counts are TOTAL rows, not just incident summarization)
# ============================================================
ALL_CUSTOMERS = [
    # Top tier (1000+ rows)
    'hnaprod',                    # v9.0.3, 1586 rows
    'ashcompanies',               # v6.0.5, 1393 rows
    'kearney',                    # v11.2.0, 1384 rows
    'ashcompaniestest',           # v6.0.5, 1365 rows
    'invitedclubs',               # v11.2.0, 1319 rows
    'leaguedata',                 # v6.1.3, 990 rows
    'ltcg',                       # v12.0.6, 755 rows
    'aleraprod',                  # v9.0.3, 697 rows
    'aleratest',                  # v9.0.3, 669 rows
    'irm',                        # v11.2.0, 651 rows
    # Mid tier (200-500 rows)
    'admabioprod',                # v9.0.3, 499 rows
    'modernatxtest',              # v11.1.4, 427 rows
    'inogen',                     # v12.0.6, 413 rows
    'cscglobal',                  # v12.1.1, 385 rows
    'tetratech',                  # v9.0.3, 360 rows
    'puretpsmtestingtemp',        # v9.0.3, 326 rows
    'enlyte',                     # v11.1.4, 271 rows
    'admabiotest',                # v9.0.3, 255 rows
    'capstonelogisticsqa',        # v9.0.3, 256 rows
    'eidebailly',                 # v11.2.0, 215 rows
    'capstonelogistics',          # v9.0.3, 198 rows
    'carislifesciencesdev',       # v8.2.0, 195 rows
    'ncratleosefix',              # v11.1.4, 180 rows
    'sdzwa',                      # v9.0.3, 180 rows
    'ayahealthcaretest',          # v8.2.0, 166 rows
    'zs',                         # v11.1.4, 158 rows
    'hnadevbackup',               # v9.0.3, 157 rows
    'ayahealthcaredev2',          # v8.2.0, 156 rows
    'capstonelogisticssandbox',   # v9.0.3, 134 rows
    'carpenter',                  # v9.0.3, 127 rows
    # Lower tier (50-200 rows)
    'cooleydev2',                 # v9.0.3, 105 rows
    'cainc',                      # v12.1.1, 92 rows
    'apexsystemsdev',             # v9.0.3, 90 rows
    'junipernetworks',            # v8.1.0, 89 rows
    'brinkerqa',                  # v11.1.4, 87 rows
    'servicedirectstg',           # v11.1.4, 80 rows
    'resolutionlifeustest',       # v9.0.3, 80 rows
    'am',                         # v9.0.3, 77 rows
    'deltatest',                  # v11.1.4, 74 rows
    'cdmsmithsb',                 # v9.0.3, 72 rows
    'dwt',                        # v11.2.0, 70 rows
    'stagingtp',                  # v9.0.1, 69 rows
    'brinkerdev',                 # v11.1.4, 68 rows
    'meijerdev',                  # v11.1.4, 66 rows
    'aleradev',                   # v9.0.3, 66 rows
    'eatontest',                  # v9.0.3, 66 rows
    'ewingprod',                  # v11.1.4, 65 rows
    'amtest',                     # v9.0.3, 55 rows
    'balglobal',                  # v9.0.3, 53 rows
    'conadev',                    # v9.0.1, 47 rows
    'oldcastleinfrastructure',    # v12.0.6, 43 rows
    'invisiondev',                # v11.1.4, 42 rows
    'anaplanbak',                 # v11.1.4, 41 rows
    # Small tier (<50 rows)
    'ccbsnadev',                  # v9.0.3, 40 rows
    'ncratleostest',              # v11.1.4, 40 rows
    'hilton',                     # v12.1.1, 39 rows
    'scottsdev',                  # v11.2.0, 38 rows
    'oldcastleinfrastructuredev', # v8.2.0, 38 rows
    'apexsystemsuat',             # v11.1.4, 36 rows
    'elementsolutionsinc',        # v11.2.0, 33 rows
    'zoomtest',                   # v9.0.3, 32 rows
    'kiewitsmtest',               # v9.0.1, 28 rows
    'gtusdev',                    # v11.2.0, 28 rows
    'hnasec',                     # v9.0.3, 27 rows
    'hagerty',                    # v12.0.6, 26 rows
    'prologis',                   # v9.0.3, 26 rows
    'ceg',                        # v9.0.3, 26 rows
    'constellationdev',           # v9.0.3, 25 rows
    'capstonelogisticstest',      # v9.0.3, 25 rows
    'ejgallodev',                 # v9.0.3, 24 rows
    'atlanticaviationdev',        # v9.0.3, 22 rows
    'avadev',                     # v11.1.4, 21 rows
    'telaiddev2',                 # v11.1.4, 20 rows
    'brightwaydev',               # v11.2.0, 20 rows
    'nba',                        # v10.0.0, 17 rows
    'genesyscloudservicesdev',    # v12.0.6, 15 rows
    'orthodoxuniondevel',         # v12.0.6, 15 rows
    'zoom',                       # v9.0.3, 14 rows
    'deloitteusadvisorydev',      # v9.0.3, 12 rows
    'tollbrotherssandbox',        # v9.0.3, 12 rows
    'ewingdev2',                  # v11.1.4, 12 rows
    'nbahc',                      # v10.0.0, 11 rows
    'centurytemp',                # v11.1.4, 11 rows
    'atmcodev',                   # v11.1.4, 11 rows
    'ralliantdev',                # v12.0.6, 11 rows
    'admabiodev',                 # v9.0.3, 9 rows
    'ejgalloprd',                 # v9.0.3, 9 rows
    'ejgallodev03',               # v9.0.3, 9 rows
    'nrgai',                      # v11.2.0, 9 rows
    'daikintest',                 # v11.1.4, 9 rows
    'nationalvisiondev',          # v8.0.0, 8 rows
    'nascaresg',                  # v8.1.0, 8 rows
    'dteenergysandbox',           # v11.1.4, 8 rows
    'genusprod',                  # v6.1.3, 7 rows
    'ejgalloacc',                 # v9.0.3, 7 rows
    'daikin',                     # v11.1.4, 6 rows
    'meijertest',                 # v11.1.4, 6 rows
    'zcustdevelopment',           # v12.0.6, 6 rows
    'cspire',                     # v12.1.1, 5 rows
    'gtldev',                     # v9.0.3, 5 rows
]

TABLE = 'sys_generative_ai_log_ext_staging'

COLUMNS = [
    'sys_id', 'skill_config_id', 'prompt', 'response',
    'skill_application_name', 'skill_application_version',
    'model', 'status', 'source_log', 'sys_created_on',
    'source_log_created_on'
]

# ============================================================
# Configuration
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'raw_data')
RECORDS_PER_CHUNK = 1000      # Records per date-chunk API call (max out each call)
MONTHS_BACK = 24              # Look back 24 months for data
CHUNK_DAYS = 7                # 1-week date windows (smaller = captures more data per customer)
DELAY_BETWEEN_CALLS = 4       # Seconds between API calls
DELAY_BETWEEN_CUSTOMERS = 8   # Seconds between customers (safer)
TIMEOUT_PER_CUSTOMER = 600    # 10 minutes max per customer


class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Operation timed out")


def _save_empty(customer_dir, customer_name):
    """Save an empty raw_incidents.json for tracking."""
    os.makedirs(customer_dir, exist_ok=True)
    output_file = os.path.join(customer_dir, 'raw_incidents.json')
    output_data = {
        'customer': customer_name,
        'extraction_date': datetime.now().isoformat(),
        'record_count': 0,
        'table': TABLE,
        'skill_config_id': 'Incident summarization',
        'records': []
    }
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


def save_customer(aide_client, customer_name, skip_existing=True):
    """
    Fetch and save all incident summarization records for one customer.
    Returns stats dict.
    """
    customer_dir = os.path.join(RAW_DATA_DIR, customer_name)
    output_file = os.path.join(customer_dir, 'raw_incidents.json')
    
    stats = {
        'customer': customer_name,
        'start_time': datetime.now().isoformat(),
        'total_fetched': 0,
        'incident_records': 0,
        'saved': False,
        'skipped': False,
        'error': None
    }
    
    # Skip if already exists
    if skip_existing and os.path.exists(output_file):
        # Check if it has actual records
        try:
            with open(output_file, 'r') as f:
                existing = json.load(f)
            if existing.get('record_count', 0) > 0:
                print(f"  SKIP — already have {existing['record_count']} records")
                stats['skipped'] = True
                stats['incident_records'] = existing['record_count']
                return stats
        except:
            pass  # Re-fetch if file is corrupt
    
    os.makedirs(customer_dir, exist_ok=True)
    
    # Set timeout
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(TIMEOUT_PER_CUSTOMER)
    
    try:
        all_records = []
        
        # Step 1: Discover actual data date range for this customer
        print(f"    Discovering data range...")
        try:
            df_sample = aide_client.read_customer_data(
                masked_customer_name=customer_name,
                table_name=TABLE,
                columns=['sys_created_on', 'skill_config_id'],
                limit=500
            )
            
            if len(df_sample) == 0:
                print(f"    No data at all for {customer_name}")
                signal.alarm(0)
                stats['saved'] = True
                _save_empty(customer_dir, customer_name)
                return stats
            
            # Check for incident summarization
            if 'skill_config_id' in df_sample.columns:
                df_inc_sample = df_sample[df_sample['skill_config_id'] == 'Incident summarization']
            else:
                df_inc_sample = df_sample
            
            if len(df_inc_sample) == 0:
                print(f"    No incident summarization records")
                skill_ids = list(df_sample['skill_config_id'].unique()) if 'skill_config_id' in df_sample.columns else []
                print(f"    Available skills: {skill_ids}")
                signal.alarm(0)
                stats['saved'] = True
                _save_empty(customer_dir, customer_name)
                return stats
            
            # Find date range
            dates = pd.to_datetime(df_inc_sample['sys_created_on'], errors='coerce')
            min_date = dates.min()
            max_date = dates.max()
            print(f"    Data range: {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')} ({len(df_inc_sample)} inc rows in sample)")
            
        except Exception as e:
            print(f"    Discovery failed ({e}), using default 12-month range")
            max_date = pd.Timestamp.now()
            min_date = max_date - pd.DateOffset(months=MONTHS_BACK)
        
        time.sleep(DELAY_BETWEEN_CALLS)
        
        # Step 2: Fetch data in date chunks across the full range
        # Expand range by 1 week on each side for safety
        fetch_start = (min_date - pd.DateOffset(days=7)).normalize()
        fetch_end = (max_date + pd.DateOffset(days=7)).normalize()
        
        current = fetch_start
        chunk_num = 0
        
        while current < fetch_end:
            chunk_end = min(current + pd.DateOffset(days=CHUNK_DAYS), fetch_end)
            chunk_num += 1
            
            start_str = current.strftime('%Y-%m-%d')
            end_str = chunk_end.strftime('%Y-%m-%d')
            
            print(f"    Chunk {chunk_num} [{start_str} to {end_str}]...", end=' ')
            
            try:
                df = aide_client.read_customer_data(
                    masked_customer_name=customer_name,
                    table_name=TABLE,
                    columns=COLUMNS,
                    start_date=start_str,
                    end_date=end_str,
                    limit=RECORDS_PER_CHUNK
                )
                
                if len(df) == 0:
                    print("0 rows")
                    current = chunk_end
                    time.sleep(1)  # Short delay for empty chunks
                    continue
                
                stats['total_fetched'] += len(df)
                
                # Filter to incident summarization
                if 'skill_config_id' in df.columns:
                    df_inc = df[df['skill_config_id'] == 'Incident summarization']
                else:
                    df_inc = df
                
                print(f"{len(df)} rows, {len(df_inc)} incident")
                
                if len(df_inc) > 0:
                    records = df_inc.to_dict('records')
                    # Clean NaN/Timestamp values
                    for rec in records:
                        for k, v in rec.items():
                            try:
                                if not isinstance(v, str) and pd.isna(v):
                                    rec[k] = None
                            except (TypeError, ValueError):
                                pass
                            if isinstance(v, pd.Timestamp):
                                rec[k] = str(v)
                    all_records.extend(records)
                
                time.sleep(DELAY_BETWEEN_CALLS)
                
            except Exception as e:
                print(f"error: {e}")
                time.sleep(DELAY_BETWEEN_CALLS)
            
            current = chunk_end
        
        signal.alarm(0)  # Cancel timeout
        
        stats['incident_records'] = len(all_records)
        
        # Deduplicate by sys_id if available
        if all_records and 'sys_id' in all_records[0]:
            seen = set()
            unique = []
            for r in all_records:
                sid = r.get('sys_id')
                if sid and sid not in seen:
                    seen.add(sid)
                    unique.append(r)
            if len(unique) < len(all_records):
                print(f"    Deduped: {len(all_records)} -> {len(unique)}")
                all_records = unique
                stats['incident_records'] = len(all_records)
        
        # Save
        output_data = {
            'customer': customer_name,
            'extraction_date': datetime.now().isoformat(),
            'record_count': len(all_records),
            'table': TABLE,
            'skill_config_id': 'Incident summarization',
            'columns': COLUMNS,
            'records': all_records
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        stats['saved'] = True
        stats['output_file'] = output_file
        file_size = os.path.getsize(output_file) / (1024 * 1024)
        stats['file_size_mb'] = round(file_size, 2)
        
        print(f"    SAVED: {len(all_records)} records ({file_size:.2f} MB)")
        
    except TimeoutError:
        signal.alarm(0)
        stats['error'] = 'Timeout'
        print(f"    TIMEOUT after {TIMEOUT_PER_CUSTOMER}s")
    except Exception as e:
        signal.alarm(0)
        stats['error'] = str(e)
        print(f"    ERROR: {e}")
        traceback.print_exc()
    
    stats['end_time'] = datetime.now().isoformat()
    return stats


def save_progress(all_stats, batch_label=''):
    """Save intermediate progress summary."""
    summary = {
        'timestamp': datetime.now().isoformat(),
        'batch': batch_label,
        'total_customers': len(all_stats),
        'successful': sum(1 for s in all_stats if s.get('saved')),
        'skipped': sum(1 for s in all_stats if s.get('skipped')),
        'failed': sum(1 for s in all_stats if not s.get('saved') and not s.get('skipped')),
        'total_incident_records': sum(s.get('incident_records', 0) for s in all_stats),
        'details': all_stats
    }
    
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    summary_file = os.path.join(RAW_DATA_DIR, '_extraction_summary.json')
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    return summary


def run(customers, skip_existing=True, batch_label='full'):
    """Main run function."""
    print("=" * 70)
    print("SAVE RAW INCIDENTS — V2 Pipeline")
    print("=" * 70)
    print(f"Customers: {len(customers)}")
    print(f"Output: {RAW_DATA_DIR}")
    print(f"Records per chunk: {RECORDS_PER_CHUNK}")
    print(f"Chunk size: {CHUNK_DAYS} days, lookback: {MONTHS_BACK} months")
    print(f"Skip existing: {skip_existing}")
    print(f"Delay: {DELAY_BETWEEN_CALLS}s between calls, {DELAY_BETWEEN_CUSTOMERS}s between customers")
    print("=" * 70)
    
    aide_client = AIDE()
    all_stats = []
    
    for idx, customer in enumerate(customers, 1):
        print(f"\n[{idx}/{len(customers)}] {customer}")
        
        stats = save_customer(aide_client, customer, skip_existing=skip_existing)
        all_stats.append(stats)
        
        # Save progress every 10 customers
        if idx % 10 == 0:
            summary = save_progress(all_stats, batch_label)
            total_inc = summary['total_incident_records']
            print(f"\n  --- Progress: {idx}/{len(customers)} customers, {total_inc} total incident records ---\n")
        
        # Delay between customers
        if idx < len(customers):
            time.sleep(DELAY_BETWEEN_CUSTOMERS)
    
    # Final summary
    summary = save_progress(all_stats, batch_label)
    
    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"Total customers: {summary['total_customers']}")
    print(f"Successful: {summary['successful']}")
    print(f"Skipped: {summary['skipped']}")
    print(f"Failed: {summary['failed']}")
    print(f"Total incident records: {summary['total_incident_records']}")
    
    # Print per-customer stats
    for s in all_stats:
        status = 'SKIP' if s.get('skipped') else ('OK' if s.get('saved') else 'FAIL')
        count = s.get('incident_records', 0)
        err = f" — {s.get('error')}" if s.get('error') else ''
        print(f"  {status:4s} {s['customer']:30s} {count:5d} records{err}")
    
    print("=" * 70)
    return all_stats


# ============================================================
# Entry points
# ============================================================

def main_test():
    """Test with 3 customers."""
    test_customers = ['ashcompanies', 'hnaprod', 'kearney']
    run(test_customers, skip_existing=False, batch_label='test')


def main_batch(batch_num):
    """Run a specific batch (1-5), 20 customers each."""
    batch_size = 20
    start = (batch_num - 1) * batch_size
    end = min(start + batch_size, len(ALL_CUSTOMERS))
    batch = ALL_CUSTOMERS[start:end]
    
    if not batch:
        print(f"Batch {batch_num} is empty (only {len(ALL_CUSTOMERS)} customers total)")
        return
    
    print(f"\nBatch {batch_num}: customers {start+1}-{end} ({len(batch)} customers)")
    print(f"Customers: {', '.join(batch)}")
    run(batch, skip_existing=True, batch_label=f'batch_{batch_num}')


def main_full():
    """Run all customers."""
    run(ALL_CUSTOMERS, skip_existing=True, batch_label='full')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            main_test()
        elif sys.argv[1] == '--batch' and len(sys.argv) > 2:
            main_batch(int(sys.argv[2]))
        elif sys.argv[1] == '--full':
            main_full()
        else:
            print("Usage:")
            print("  python save_raw_incidents_v2.py --test        # Test with 3 customers")
            print("  python save_raw_incidents_v2.py --batch 1     # Batch 1 of 5 (20 customers)")
            print("  python save_raw_incidents_v2.py --batch 2     # Batch 2 of 5")
            print("  python save_raw_incidents_v2.py --full        # All 100 customers")
    else:
        # Default: full run
        main_full()
