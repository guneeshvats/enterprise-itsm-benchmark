"""
Script to extract incident data from AIDE's sys_generative_ai_log_ext_staging table.
Handles multiple prompt formats and missing fields gracefully.
"""

import os
import json
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
from aide import AIDE


class IncidentExtractor:
    """Extract and parse incident data from AIDE."""
    
    def __init__(self, customer_name: str):
        """
        Initialize the extractor for a specific customer.
        
        Args:
            customer_name: The masked customer name in AIDE
        """
        self.customer_name = customer_name
        self.aide = AIDE()
        self.extraction_stats = {
            'total_records': 0,
            'successfully_parsed': 0,
            'failed_to_parse': 0,
            'missing_fields': {}
        }
    
    def extract_data_from_aide(self, limit: Optional[int] = None) -> pd.DataFrame:
        """
        Extract data from AIDE for the specified customer.
        
        Args:
            limit: Maximum number of records to extract (None for all)
            
        Returns:
            DataFrame with extracted records
        """
        print(f"Extracting data for customer: {self.customer_name}")
        
        # Specify columns we need from the table
        columns = [
            'sys_id', 'skill_config_id', 'prompt', 'response', 
            'skill_application_name', 'skill_application_version',
            'model', 'status', 'source_log', 'sys_created_on', 
            'source_log_created_on'
        ]
        
        # Read data from AIDE
        df = self.aide.read_customer_data(
            masked_customer_name=self.customer_name,
            table_name="sys_generative_ai_log_ext_staging",
            columns=columns,
            limit=limit
        )
        
        print(f"Retrieved {len(df)} records from AIDE")
        
        # Filter for Incident summarization only
        df_filtered = df[df['skill_config_id'] == 'Incident summarization'].copy()
        print(f"Filtered to {len(df_filtered)} 'Incident summarization' records")
        
        self.extraction_stats['total_records'] = len(df_filtered)
        
        return df_filtered
    
    def parse_prompt_field(self, prompt_text: str) -> Dict[str, Any]:
        """
        Parse the prompt field to extract incident information.
        Handles multiple formats and missing fields.
        
        Args:
            prompt_text: The raw prompt text
            
        Returns:
            Dictionary with parsed incident data
        """
        incident_data = {}
        
        try:
            # Clean the text
            text = prompt_text.replace("\\n", "\n")
            
            # Extract SHORT_DESCRIPTION
            incident_data['short_description'] = self._extract_field(
                text, r'SHORT_DESCRIPTION[:\s]*(.+?)(?:\n|DESCRIPTION|$)', 
                default=None
            )
            
            # Extract DESCRIPTION
            incident_data['description'] = self._extract_field(
                text, r'DESCRIPTION[:\s]*(.+?)(?:\n\n|PRIORITY|STATE|An array of activities|$)',
                default=None,
                multiline=True
            )
            
            # Extract PRIORITY
            incident_data['priority'] = self._extract_field(
                text, r'PRIORITY[:\s]*(.+?)(?:\n|$)',
                default=None
            )
            
            # Extract STATE
            incident_data['state'] = self._extract_field(
                text, r'STATE[:\s]*(.+?)(?:\n|$)',
                default=None
            )
            
            # Extract Severity
            incident_data['severity'] = self._extract_field(
                text, r'Severity of [Ii]ncident based on urgency and impact[:\s]*(.+?)(?:\n|$)',
                default=None
            )
            
            # Extract ACTIVITIES
            incident_data['activities'] = self._extract_activities(text)
            
            # Extract CIs Affected
            incident_data['cis_affected'] = self._extract_cis_affected(text)
            
            # Extract Task SLA
            incident_data['task_sla'] = self._extract_task_sla(text)
            
            # Extract Impacted Service
            incident_data['impacted_service'] = self._extract_impacted_service(text)
            
            # Extract Summary Sections (from the prompt instructions)
            incident_data['summary_sections'] = self._extract_summary_sections(text)
            
            # Track missing fields
            self._track_missing_fields(incident_data)
            
            self.extraction_stats['successfully_parsed'] += 1
            
        except Exception as e:
            print(f"Error parsing prompt: {str(e)}")
            self.extraction_stats['failed_to_parse'] += 1
            incident_data['parsing_error'] = str(e)
        
        return incident_data
    
    def _extract_field(self, text: str, pattern: str, default: Any = None, 
                      multiline: bool = False) -> Optional[str]:
        """Extract a single field using regex pattern."""
        flags = re.DOTALL if multiline else 0
        match = re.search(pattern, text, flags)
        if match:
            value = match.group(1).strip()
            return value if value else default
        return default
    
    def _extract_activities(self, text: str) -> List[Dict[str, Any]]:
        """Extract activities array from the prompt."""
        activities = []
        
        # Find the activities section
        activities_match = re.search(
            r'An array of activities.*?:\s*<!\[ACTIVITY_START\]>(.*?)<!\[ACTIVITY_END\]>',
            text,
            re.DOTALL
        )
        
        if not activities_match:
            return activities
        
        activities_text = activities_match.group(1)
        
        # Split by creation date pattern
        activity_entries = re.findall(
            r'<Creation date:\s*([^>]+)>\s*(?:comments|work_notes)\s*(?:by\s*(?:agent|user|system))?\s*:\s*(.+?)(?=<Creation date:|$)',
            activities_text,
            re.DOTALL
        )
        
        for date, content in activity_entries:
            activities.append({
                'creation_date': date.strip(),
                'content': content.strip()
            })
        
        return activities
    
    def _extract_cis_affected(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract CIs Affected section."""
        ci_match = re.search(
            r'<AFFECTED CI START>(.*?)<AFFECTED CI END>',
            text,
            re.DOTALL
        )
        
        if not ci_match:
            return None
        
        ci_text = ci_match.group(1).strip()
        
        # Extract CI name
        ci_name_match = re.search(r'The name of the affected configuration item \(CI\)\s*:\s*(.+?)(?:\n|$)', ci_text)
        
        return {
            'raw_text': ci_text,
            'ci_name': ci_name_match.group(1).strip() if ci_name_match else None
        }
    
    def _extract_task_sla(self, text: str) -> List[Dict[str, Any]]:
        """Extract Task SLA information."""
        slas = []
        
        # Find all SLA sections
        sla_sections = re.findall(
            r'<SLAS START>(.*?)<SLAS END>',
            text,
            re.DOTALL
        )
        
        for sla_text in sla_sections:
            sla_data = {}
            
            # Extract SLA fields
            sla_data['breached'] = self._extract_field(sla_text, r'SLA Breached\s*:\s*(.+?)(?:\n|$)')
            sla_data['breach_time'] = self._extract_field(sla_text, r'SLA Breach Time\s*:\s*(.+?)(?:\n|$)')
            sla_data['name'] = self._extract_field(sla_text, r'SLA Name\s*:\s*(.+?)(?:\n|$)')
            sla_data['state'] = self._extract_field(sla_text, r'SLA State\s*:\s*(.+?)(?:\n|$)')
            sla_data['relative_time_remaining'] = self._extract_field(
                sla_text, r'Relative time remaining before SLA breaches\s*:\s*(.+?)(?:\n|$)'
            )
            
            slas.append(sla_data)
        
        return slas if slas else None
    
    def _extract_impacted_service(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract Impacted Service information."""
        service_match = re.search(
            r'<IMPACTED SERVICE START>(.*?)<IMPACTED SERVICE END>',
            text,
            re.DOTALL
        )
        
        if not service_match:
            return None
        
        service_text = service_match.group(1).strip()
        
        return {
            'raw_text': service_text,
            'no_information': 'No information available' in service_text
        }
    
    def _extract_summary_sections(self, text: str) -> Dict[str, str]:
        """Extract the summary section instructions (what the LLM should generate)."""
        sections = {}
        
        # Look for the instruction part that defines what should be in the summary
        instruction_match = re.search(
            r'Based on the given input.*?extract that into following sections:(.*?)(?:Always generate|$)',
            text,
            re.DOTALL
        )
        
        if instruction_match:
            sections['instructions'] = instruction_match.group(1).strip()
        
        return sections if sections else None
    
    def _track_missing_fields(self, incident_data: Dict[str, Any]) -> None:
        """Track which fields are missing for statistics."""
        for field, value in incident_data.items():
            if value is None or (isinstance(value, (list, dict)) and not value):
                if field not in self.extraction_stats['missing_fields']:
                    self.extraction_stats['missing_fields'][field] = 0
                self.extraction_stats['missing_fields'][field] += 1
    
    def process_dataframe(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Process the entire dataframe and extract all incident records.
        
        Args:
            df: DataFrame from AIDE
            
        Returns:
            List of extracted incident records
        """
        extracted_records = []
        
        print(f"\nProcessing {len(df)} records...")
        
        for idx, row in df.iterrows():
            try:
                # Extract metadata from columns
                record = {
                    'metadata': {
                        'sys_id': row.get('sys_id'),
                        'skill_config_id': row.get('skill_config_id'),
                        'skill_application_name': row.get('skill_application_name'),
                        'skill_application_version': row.get('skill_application_version'),
                        'model': row.get('model'),
                        'status': row.get('status'),
                        'source_log': row.get('source_log'),
                        'sys_created_on': str(row.get('sys_created_on')) if pd.notna(row.get('sys_created_on')) else None,
                        'source_log_created_on': str(row.get('source_log_created_on')) if pd.notna(row.get('source_log_created_on')) else None,
                    }
                }
                
                # Parse the prompt field
                prompt_text = row.get('prompt', '')
                if prompt_text:
                    record['incident_data'] = self.parse_prompt_field(prompt_text)
                else:
                    record['incident_data'] = {'error': 'Empty prompt field'}
                    self.extraction_stats['failed_to_parse'] += 1
                
                # Add the LLM response
                record['llm_response'] = row.get('response')
                
                extracted_records.append(record)
                
                # Progress indicator
                if (idx + 1) % 100 == 0:
                    print(f"Processed {idx + 1}/{len(df)} records...")
                    
            except Exception as e:
                print(f"Error processing record {idx}: {str(e)}")
                self.extraction_stats['failed_to_parse'] += 1
        
        print(f"\nCompleted processing {len(extracted_records)} records")
        
        return extracted_records
    
    def save_to_json(self, records: List[Dict[str, Any]], output_path: str) -> None:
        """
        Save extracted records to a JSON file.
        
        Args:
            records: List of extracted incident records
            output_path: Path to save the JSON file
        """
        output_data = {
            'customer': self.customer_name,
            'extraction_date': datetime.now().isoformat(),
            'statistics': self.extraction_stats,
            'records': records
        }
        
        # Create directory if it doesn't exist
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nSaved {len(records)} records to {output_path}")
        print(f"\nExtraction Statistics:")
        print(f"  Total records: {self.extraction_stats['total_records']}")
        print(f"  Successfully parsed: {self.extraction_stats['successfully_parsed']}")
        print(f"  Failed to parse: {self.extraction_stats['failed_to_parse']}")
        print(f"\nMissing fields frequency:")
        for field, count in sorted(self.extraction_stats['missing_fields'].items(), 
                                   key=lambda x: x[1], reverse=True):
            print(f"  {field}: {count} records")
    
    def print_statistics(self) -> None:
        """Print extraction statistics."""
        print("\n" + "="*60)
        print("EXTRACTION STATISTICS")
        print("="*60)
        print(f"Customer: {self.customer_name}")
        print(f"Total records: {self.extraction_stats['total_records']}")
        print(f"Successfully parsed: {self.extraction_stats['successfully_parsed']}")
        print(f"Failed to parse: {self.extraction_stats['failed_to_parse']}")
        
        if self.extraction_stats['missing_fields']:
            print("\nMissing Fields (sorted by frequency):")
            for field, count in sorted(self.extraction_stats['missing_fields'].items(), 
                                       key=lambda x: x[1], reverse=True):
                percentage = (count / self.extraction_stats['total_records']) * 100
                print(f"  {field}: {count} ({percentage:.1f}%)")
        print("="*60)


def main():
    """Main execution function."""
    
    # Configuration
    CUSTOMER_NAME = "cfaprod"  # Change this for different customers
    LIMIT = None  # Set to None to extract all records, or a number to limit
    
    # Use absolute path to avoid permission issues
    script_dir = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(script_dir, "extracted_data")
    
    # Create output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{CUSTOMER_NAME}_incidents_{timestamp}.json"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Initialize extractor
    print("="*60)
    print("INCIDENT DATA EXTRACTION FROM AIDE")
    print("="*60)
    
    extractor = IncidentExtractor(customer_name=CUSTOMER_NAME)
    
    # Extract data from AIDE
    df = extractor.extract_data_from_aide(limit=LIMIT)
    
    if df.empty:
        print("No records found. Exiting.")
        return
    
    # Process and parse all records
    extracted_records = extractor.process_dataframe(df)
    
    # Save to JSON
    extractor.save_to_json(extracted_records, output_path)
    
    # Print final statistics
    extractor.print_statistics()
    
    print(f"\n✅ Extraction complete! Output saved to: {output_path}")


if __name__ == "__main__":
    main()
