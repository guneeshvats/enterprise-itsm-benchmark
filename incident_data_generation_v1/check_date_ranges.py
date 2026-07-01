"""
Check date ranges of data for each customer in AIDE.
"""

from aide import AIDE
import pandas as pd
from datetime import datetime

def check_customer_dates(customer_name: str) -> None:
    """Check date range for a single customer."""
    print(f"\n{'='*60}")
    print(f"Checking {customer_name}")
    print(f"{'='*60}")
    
    try:
        # Get a sample of records
        df = aide.read_customer_data(
            masked_customer_name=customer_name,
            table_name="sys_generative_ai_log_ext_staging",
            columns=['sys_created_on', 'skill_config_id'],
            limit=1000  # Get a good sample
        )
        
        if len(df) == 0:
            print(f"❌ No data found for {customer_name}")
            return
        
        # Convert to datetime
        df['sys_created_on'] = pd.to_datetime(df['sys_created_on'])
        
        # Get overall stats
        print("\n📊 Overall Stats:")
        print(f"Total records in sample: {len(df)}")
        print(f"Earliest record: {df['sys_created_on'].min().strftime('%Y-%m-%d')}")
        print(f"Latest record: {df['sys_created_on'].max().strftime('%Y-%m-%d')}")
        print(f"Date span: {(df['sys_created_on'].max() - df['sys_created_on'].min()).days} days")
        
        # Get incident summarization stats
        df_incidents = df[df['skill_config_id'] == 'Incident summarization']
        if len(df_incidents) > 0:
            print("\n🎯 Incident Summarization Records:")
            print(f"Count in sample: {len(df_incidents)}")
            print(f"Earliest: {df_incidents['sys_created_on'].min().strftime('%Y-%m-%d')}")
            print(f"Latest: {df_incidents['sys_created_on'].max().strftime('%Y-%m-%d')}")
            print(f"Date span: {(df_incidents['sys_created_on'].max() - df_incidents['sys_created_on'].min()).days} days")
        else:
            print("\n⚠️ No incident summarization records found in sample")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")

def main():
    # List of customers to check
    customers = [
        'cfaprod',      # Known working customer
        'nvidia',       # Target customer
        'aeiprod',     # Other customers
        'sakondev',
        'cmptest',
        'spgiga',
        'trunk'
    ]
    
    print("\n🔍 CHECKING DATE RANGES IN AIDE")
    print("="*60)
    
    for customer in customers:
        check_customer_dates(customer)
        print("\nWaiting 2 seconds before next customer...")
        import time
        time.sleep(2)
    
    print("\n✅ Check complete!")

if __name__ == "__main__":
    # Initialize AIDE
    aide = AIDE()
    main()
