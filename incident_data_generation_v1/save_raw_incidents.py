"""
Save raw incident records from AIDE to JSON files.
Creates one folder per customer with all their incident summarization records.
"""

import os
import json
import signal
import time
from datetime import datetime, timedelta
from typing import List, Optional, Generator, Tuple
import pandas as pd
from dateutil.relativedelta import relativedelta
from aide import AIDE
from tqdm import tqdm


class TimeoutError(Exception):
    """Custom timeout exception."""
    pass


def timeout_handler(signum, frame):
    """Handler for timeout signal."""
    raise TimeoutError("Operation timed out")


class IncidentDataSaver:
    """Save incident data from AIDE to organized JSON files."""
    
    def __init__(self, output_base_dir: str):
        """
        Initialize the data saver.
        
        Args:
            output_base_dir: Base directory for saving customer data
        """
        self.output_base_dir = output_base_dir
        self.aide = AIDE()
        self.stats = {}
    
    def save_customer_data(self, customer_name: str, 
                          start_date: str = None,
                          end_date: str = None,
                          months_per_chunk: int = 1,
                          skip_existing: bool = False) -> dict:
        """
        Save incident data for a single customer using date-based chunks.
        Automatically discovers the data date range and fetches only relevant periods.
        
        Args:
            customer_name: Masked customer name
            start_date: Start date in YYYY-MM-DD format (auto-discovered if None)
            end_date: End date in YYYY-MM-DD format (defaults to today if None)
            months_per_chunk: Number of months to fetch per chunk
            skip_existing: Skip if customer data exists
            
        Returns:
            Statistics dictionary
        """
        # Dynamic end date: default to today
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        # Default start date: 3 months ago (covers recent data without wasting calls)
        if start_date is None:
            start_date = (datetime.now() - relativedelta(months=3)).strftime("%Y-%m-%d")
        print(f"\n{'='*60}")
        print(f"Processing customer: {customer_name}")
        print(f"{'='*60}")
        
        # Check if already exists
        if skip_existing:
            expected_file = os.path.join(self.output_base_dir, customer_name, 'raw_incidents.json')
            if os.path.exists(expected_file):
                print(f"⏭️  Skipping {customer_name} - already exists at {expected_file}")
                return {
                    'customer': customer_name,
                    'skipped': True,
                    'reason': 'Already exists',
                    'file': expected_file
                }
        
        stats = {
            'customer': customer_name,
            'start_time': datetime.now().isoformat(),
            'total_records': 0,
            'incident_records': 0,
            'saved': False,
            'skipped': False,
            'error': None
        }
        
        try:
            # Fetch data from AIDE in batches with pagination
            print(f"📥 Fetching data from AIDE...")
            
            columns = [
                'sys_id', 'skill_config_id', 'prompt', 'response',
                'skill_application_name', 'skill_application_version',
                'model', 'status', 'source_log', 'sys_created_on',
                'source_log_created_on'
            ]
            
            # Initialize stats
            stats['chunks_processed'] = 0
            stats['total_records'] = 0
            stats['incident_records'] = 0
            
            # First, discover actual data range for this customer to avoid wasting API calls
            print(f"\n🔍 Discovering data range for {customer_name}...")
            try:
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(120)  # 2 minute timeout for discovery
                df_sample = self.aide.read_customer_data(
                    masked_customer_name=customer_name,
                    table_name="sys_generative_ai_log_ext_staging",
                    columns=['sys_created_on', 'skill_config_id'],
                    limit=500
                )
                signal.alarm(0)
                if len(df_sample) > 0:
                    # Filter to incident summarization to find actual data range
                    df_incident_sample = df_sample[df_sample['skill_config_id'] == 'Incident summarization']
                    if len(df_incident_sample) > 0:
                        min_date = pd.to_datetime(df_incident_sample['sys_created_on']).min()
                        max_date = pd.to_datetime(df_incident_sample['sys_created_on']).max()
                        print(f"  ℹ️ Incident summarization data range:")
                        print(f"    Earliest: {min_date.strftime('%Y-%m-%d')}")
                        print(f"    Latest: {max_date.strftime('%Y-%m-%d')}")
                        print(f"    Span: {(max_date - min_date).days} days")
                        print(f"    Sample incident records: {len(df_incident_sample)} out of {len(df_sample)} total")
                        # Auto-adjust start_date to data range (with 1-week buffer before earliest)
                        discovered_start = (min_date - pd.Timedelta(days=7)).strftime('%Y-%m-%d')
                        discovered_end = (max_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
                        # Only narrow the range, never widen beyond user-specified
                        if start_date and discovered_start > start_date:
                            print(f"  📅 Narrowing start_date from {start_date} to {discovered_start} (no data before this)")
                            start_date = discovered_start
                    else:
                        print(f"  ⚠️ No incident summarization records in sample for {customer_name}")
                        print(f"    Found {len(df_sample)} total records but none with skill_config_id='Incident summarization'")
                else:
                    print(f"  ⚠️ No data found for {customer_name}")
            except TimeoutError:
                signal.alarm(0)
                print(f"  ⚠️ Data range discovery timed out, proceeding with specified dates")
            except Exception as e:
                signal.alarm(0)
                print(f"  ⚠️ Error checking date range: {str(e)}, proceeding with specified dates")
            
            # Convert dates to datetime
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            
            print(f"📅 Date range: {start_date} to {end_date}")
            print(f"📆 Chunk size: {months_per_chunk} month(s)")
            
            # Create date chunks
            all_dfs = []
            chunk_num = 1
            current_start = start_dt
            
            while current_start < end_dt:
                # Calculate chunk end date
                chunk_end = min(
                    current_start + relativedelta(months=months_per_chunk),
                    end_dt
                )
                
                chunk_start_str = current_start.strftime("%Y-%m-%d")
                chunk_end_str = chunk_end.strftime("%Y-%m-%d")
                
                print(f"\n📃 Chunk {chunk_num}: {chunk_start_str} to {chunk_end_str}")
                
                # Set timeout (2.5 minutes per chunk for safety)
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(150)  # 2.5 minutes per chunk
                
                try:
                    # Fetch records for this date range (lower limit to avoid AIDE crashes)
                    df_chunk = self.aide.read_customer_data(
                        masked_customer_name=customer_name,
                        table_name="sys_generative_ai_log_ext_staging",
                        columns=columns,
                        start_date=chunk_start_str,
                        end_date=chunk_end_str,
                        limit=200  # Lower limit per chunk for stability
                    )
                    signal.alarm(0)  # Cancel alarm
                    
                    print(f"  ✅ Fetched {len(df_chunk)} records")
                    
                    if len(df_chunk) > 0:
                        all_dfs.append(df_chunk)
                        stats['total_records'] += len(df_chunk)
                    
                    stats['chunks_processed'] += 1
                    
                except TimeoutError:
                    signal.alarm(0)
                    print(f"  ⚠️  Chunk timed out, skipping...")
                except Exception as e:
                    signal.alarm(0)
                    print(f"  ⚠️  Error: {str(e)}")
                
                # Move to next chunk
                current_start = chunk_end
                chunk_num += 1
                
                # Delay between chunks to avoid overwhelming AIDE
                time.sleep(2)
            
            # Combine all chunks
            if len(all_dfs) == 0:
                print(f"❌ No data fetched for {customer_name}")
                df = pd.DataFrame()
            else:
                df = pd.concat(all_dfs, ignore_index=True)
                print(f"\n✅ Total fetched: {len(df)} records across {len(all_dfs)} chunks")
            
            # Filter for incident summarization after fetching
            if len(df) > 0:
                df_incidents = df[df['skill_config_id'] == 'Incident summarization'].copy()
            else:
                df_incidents = pd.DataFrame()
            
            stats['incident_records'] = len(df_incidents)
            
            print(f"🔍 Filtered to {len(df_incidents)} incident summarization records")
            
            if len(df_incidents) == 0:
                print(f"⚠️  No incident records found for {customer_name}")
                # Still save an empty file for tracking
                try:
                    customer_dir = os.path.join(self.output_base_dir, customer_name)
                    os.makedirs(customer_dir, exist_ok=True)
                except PermissionError:
                    base_dir = os.path.dirname(os.path.abspath(__file__))
                    customer_dir = os.path.join(base_dir, 'raw_data', customer_name)
                    os.makedirs(customer_dir, exist_ok=True)
                
                output_file = os.path.join(customer_dir, 'raw_incidents.json')
                output_data = {
                    'customer': customer_name,
                    'extraction_date': datetime.now().isoformat(),
                    'record_count': 0,
                    'table': 'sys_generative_ai_log_ext_staging',
                    'skill_config_id': 'Incident summarization',
                    'records': []
                }
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, indent=2, ensure_ascii=False)
                
                stats['saved'] = True
                stats['output_file'] = output_file
                return stats
            
            # Create customer directory
            try:
                customer_dir = os.path.join(self.output_base_dir, customer_name)
                os.makedirs(customer_dir, exist_ok=True)
            except PermissionError:
                # Fallback to current directory
                base_dir = os.path.dirname(os.path.abspath(__file__))
                customer_dir = os.path.join(base_dir, 'raw_data', customer_name)
                os.makedirs(customer_dir, exist_ok=True)
            
            # Convert to records format efficiently
            print(f"💾 Converting and saving data...")
            records = df_incidents.to_dict('records')
            
            # Clean up NaN values
            for record in records:
                for key, value in record.items():
                    if pd.isna(value):
                        record[key] = None
                    elif isinstance(value, pd.Timestamp):
                        record[key] = str(value)
            
            # Save to JSON
            output_file = os.path.join(customer_dir, 'raw_incidents.json')
            
            output_data = {
                'customer': customer_name,
                'extraction_date': datetime.now().isoformat(),
                'record_count': len(records),
                'table': 'sys_generative_ai_log_ext_staging',
                'skill_config_id': 'Incident summarization',
                'records': records
            }
            
            # Save with progress for large files
            print(f"💾 Writing to file...")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            stats['saved'] = True
            stats['output_file'] = output_file
            stats['file_size_mb'] = os.path.getsize(output_file) / (1024 * 1024)
            
            print(f"💾 Saved to: {output_file}")
            print(f"📊 File size: {stats['file_size_mb']:.2f} MB")
            print(f"✅ Successfully saved {len(records)} records")
            
        except TimeoutError as e:
            print(f"⏱️  Timeout: {str(e)}")
            stats['error'] = 'Timeout after 5 minutes'
            stats['saved'] = False
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            stats['error'] = str(e)
            stats['saved'] = False
        finally:
            # Make sure alarm is cancelled
            signal.alarm(0)
        
        stats['end_time'] = datetime.now().isoformat()
        
        return stats
    
    def save_multiple_customers(self, customer_list: List[str], 
                                start_date: str = None,
                                end_date: str = None,
                                months_per_chunk: int = 1,
                                skip_existing: bool = False) -> dict:
        """
        Save data for multiple customers.
        
        Args:
            customer_list: List of customer names
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            months_per_chunk: Number of months to fetch per chunk
            skip_existing: Skip if customer data exists
            
        Returns:
            Overall statistics
        """
        print("\n" + "="*60)
        print("SAVING RAW INCIDENT DATA")
        print("="*60)
        print(f"Customers: {len(customer_list)}")
        print(f"Output directory: {self.output_base_dir}")
        print(f"Date range: {start_date or 'auto-discover'} to {end_date or 'today'}")
        print(f"Months per chunk: {months_per_chunk}")
        print("="*60)
        
        all_stats = []
        
        for idx, customer in enumerate(customer_list, 1):
            print(f"\n[{idx}/{len(customer_list)}] Processing {customer}...")
            
            try:
                stats = self.save_customer_data(
                    customer,
                    start_date=start_date,
                    end_date=end_date,
                    months_per_chunk=months_per_chunk,
                    skip_existing=skip_existing
                )
                all_stats.append(stats)
                self.stats[customer] = stats
            except Exception as e:
                print(f"❌ Fatal error for {customer}: {str(e)}")
                all_stats.append({
                    'customer': customer,
                    'saved': False,
                    'error': f'Fatal error: {str(e)}'
                })
            
            # Longer delay between customers to avoid overwhelming AIDE
            if idx < len(customer_list):
                print("⏳ Waiting 5 seconds before next customer...")
                time.sleep(5)
        
        # Save summary
        self._save_summary(all_stats)
        
        # Print final summary
        self._print_summary(all_stats)
        
        return {
            'total_customers': len(customer_list),
            'successful': sum(1 for s in all_stats if s.get('saved')),
            'skipped': sum(1 for s in all_stats if s.get('skipped')),
            'failed': sum(1 for s in all_stats if not s.get('saved') and not s.get('skipped')),
            'customer_stats': all_stats
        }
    
    def _save_summary(self, all_stats: List[dict]) -> None:
        """Save summary statistics to JSON."""
        # Ensure output directory exists (with error handling)
        try:
            os.makedirs(self.output_base_dir, exist_ok=True)
        except PermissionError:
            print(f"⚠️  Permission error creating {self.output_base_dir}, using current directory")
            self.output_base_dir = os.path.dirname(os.path.abspath(__file__))
            os.makedirs(os.path.join(self.output_base_dir, 'raw_data'), exist_ok=True)
            self.output_base_dir = os.path.join(self.output_base_dir, 'raw_data')
        
        summary_file = os.path.join(self.output_base_dir, '_summary.json')
        
        summary = {
            'generation_date': datetime.now().isoformat(),
            'total_customers': len(all_stats),
            'successful': sum(1 for s in all_stats if s.get('saved')),
            'skipped': sum(1 for s in all_stats if s.get('skipped')),
            'failed': sum(1 for s in all_stats if not s.get('saved') and not s.get('skipped')),
            'total_incident_records': sum(s.get('incident_records', 0) for s in all_stats),
            'customer_details': all_stats
        }
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        print(f"\n📋 Summary saved to: {summary_file}")
    
    def _print_summary(self, all_stats: List[dict]) -> None:
        """Print summary statistics."""
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        
        successful = [s for s in all_stats if s.get('saved')]
        skipped = [s for s in all_stats if s.get('skipped')]
        failed = [s for s in all_stats if not s.get('saved') and not s.get('skipped')]
        
        print(f"Total customers processed: {len(all_stats)}")
        print(f"Successful: {len(successful)}")
        print(f"Skipped (already exist): {len(skipped)}")
        print(f"Failed: {len(failed)}")
        
        if successful:
            print(f"\n✅ Successful customers:")
            for s in successful:
                print(f"   {s['customer']}: {s['incident_records']} records "
                      f"({s.get('file_size_mb', 0):.2f} MB)")
        
        if skipped:
            print(f"\n⏭️  Skipped customers (already exist):")
            for s in skipped:
                print(f"   {s['customer']}")
        
        if failed:
            print(f"\n❌ Failed customers:")
            for s in failed:
                print(f"   {s['customer']}: {s.get('error', 'Unknown error')}")
        
        total_records = sum(s.get('incident_records', 0) for s in all_stats)
        print(f"\n📊 Total incident records saved: {total_records}")
        print("="*60)


def fetch_customer_data(customer_list, start_date=None, end_date=None, months_per_chunk=1, skip_existing=False):
    """Fetch data for specified customers and date range."""
    
    # Configuration
    OUTPUT_DIR = "/home/guneesh.vats/incident_data_generation/raw_data"  # Use home directory
    
    print(f"\n📦 Configuration:")
    print(f"  Customers: {', '.join(customer_list)}")
    print(f"  Date range: {start_date} to {end_date}")
    print(f"  Months per chunk: {months_per_chunk}")
    print(f"  Skip existing: {skip_existing}")
    
    # Initialize saver
    saver = IncidentDataSaver(output_base_dir=OUTPUT_DIR)
    
    # Save data
    results = saver.save_multiple_customers(
        customer_list=customer_list,
        start_date=start_date,
        end_date=end_date,
        months_per_chunk=months_per_chunk,
        skip_existing=skip_existing
    )
    
    print(f"\n✅ Fetch complete!")
    print(f"Check the output directory: {OUTPUT_DIR}")
    return results

def main_test():
    """Safe test fetch — auto-discovers data range, fetches last 3 months."""
    
    # Start with irm (most incidents)
    CUSTOMER = ['irm']  # Has good incident data
    
    # Create output directory
    import os
    import asyncio
    OUTPUT_DIR = "/home/guneesh.vats/incident_data_generation/raw_data"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create event loop for AIDE
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    print("\n🔒 SAFE DATA FETCH (auto-discovers date range)")
    print("=" * 60)
    print("Fetches last 3 months of data, one month at a time")
    print(f"Output directory: {OUTPUT_DIR}")
    
    # Auto-discover data range: start_date=None defaults to 3 months ago, end_date=None defaults to today
    results = fetch_customer_data(
        customer_list=CUSTOMER,
        start_date=None,   # Auto-discover: defaults to 3 months ago
        end_date=None,     # Auto-discover: defaults to today
        months_per_chunk=1,
        skip_existing=False
    )
    
    print("\n✨ Data fetched! Check output directory for results.")
    print("To fetch more data, increase the date range or add more customers.")


def main_full():
    """Run for all customers — auto-discovers data ranges per customer."""
    
    # All known customers with incident data
    INCIDENT_CUSTOMERS = [
        'irm',      # Most incidents
        'ceg',      # Some incidents
        'nvidia'    # Few incidents
    ]
    
    # Other customers to try
    OTHER_CUSTOMERS = [
        'cfaprod',
        'aeiprod',
        'sakondev',
        'spgiga',
        'trunk'
    ]
    
    print("\n🎯 FULL DATA EXTRACTION (auto-discovers date ranges)")
    print("=" * 60)
    
    # 1. Fetch from known incident customers (auto-discover range, last 3 months)
    print("\n1️⃣ Fetching Data from Known Incident Customers")
    recent_results = fetch_customer_data(
        customer_list=INCIDENT_CUSTOMERS,
        start_date=None,  # Auto-discover
        end_date=None,    # Today
        months_per_chunk=1,
        skip_existing=False
    )
    
    # 2. Try other customers (auto-discover range)
    print("\n2️⃣ Trying Other Customers")
    other_results = fetch_customer_data(
        customer_list=OTHER_CUSTOMERS,
        start_date=None,  # Auto-discover
        end_date=None,    # Today
        months_per_chunk=1,
        skip_existing=False
    )
    
    print("\n✨ EXTRACTION COMPLETE!")
    print("Check the following customers for incident data:")
    print(f"- Known incident customers: {', '.join(INCIDENT_CUSTOMERS)}")
    print(f"- Other customers checked: {', '.join(OTHER_CUSTOMERS)}")


if __name__ == "__main__":
    # Run test version first
    print("Running TEST version (2 customers, 100 records each)...")
    print("If this works, edit the script to run main_full() instead.\n")
    
    main_test()
    
    # After testing, uncomment this to run full extraction:
    # main_full()
