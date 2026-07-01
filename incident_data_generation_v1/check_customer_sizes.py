"""
Quick script to check the size of incident data for each customer.
"""

from aide import AIDE
import pandas as pd

def check_customer_size(customer_name):
    """Check how many incident summarization records a customer has."""
    try:
        aide = AIDE()
        
        print(f"\nChecking {customer_name}...")
        
        # Get just the skill_config_id column with a small limit to test
        df = aide.read_customer_data(
            masked_customer_name=customer_name,
            table_name="sys_generative_ai_log_ext_staging",
            columns=['skill_config_id'],
            limit=10000  # Check first 10k records
        )
        
        # Count incident summarization records
        incident_count = len(df[df['skill_config_id'] == 'Incident summarization'])
        
        print(f"✅ {customer_name}: {incident_count} incident records (in first 10k)")
        return customer_name, incident_count
        
    except Exception as e:
        print(f"❌ {customer_name}: Error - {str(e)}")
        return customer_name, -1


def main():
    """Check all customers."""
    
    # List customers from your screenshot
    customers = [
        'dellesiservicesdev',
        'cbreuat',
        'kurarayamerica',
        'richsdev',
        'centurycommunities',
        'ccitest',
        'cfaprod',
        'nvidia'
    ]
    
    print("="*60)
    print("CHECKING CUSTOMER DATA SIZES")
    print("="*60)
    
    results = []
    
    for customer in customers:
        name, count = check_customer_size(customer)
        if count >= 0:
            results.append((name, count))
    
    # Sort by count
    results.sort(key=lambda x: x[1])
    
    print("\n" + "="*60)
    print("RESULTS (sorted by size)")
    print("="*60)
    
    for name, count in results:
        print(f"{name:30s}: {count:5d} records")
    
    print("\n✅ Smallest customer: " + results[0][0])
    print(f"   ({results[0][1]} incident records)")


if __name__ == "__main__":
    main()
