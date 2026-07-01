"""
Robust script to extract incident data from AIDE for nvidia customer.
Handles multiple prompt formats with flexible parsing.
"""

import os
import json
import re
import time
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
from aide import AIDE
from tqdm import tqdm


class NvidiaIncidentExtractor:
    """Extract and parse incident data from AIDE for nvidia customer."""
    
    def __init__(self, customer_name: str = "nvidia"):
        """
        Initialize the extractor for nvidia customer.
        
        Args:
            customer_name: The masked customer name in AIDE
        """
        self.customer_name = customer_name
        self.aide = AIDE()
        self.extraction_stats = {
            'total_records': 0,
            'successfully_parsed': 0,
            'failed_to_parse': 0,
            'missing_fields': {},
            'extraction_methods': {}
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
        print("Fetching data from AIDE... (this may take a few minutes)")
        
        # Specify columns we need from the table
        columns = [
            'sys_id', 'skill_config_id', 'prompt', 'response', 
            'skill_application_name', 'skill_application_version',
            'model', 'status', 'source_log', 'sys_created_on', 
            'source_log_created_on'
        ]
        
        # Read data from AIDE with timing
        print("⏳ Querying AIDE database...")
        print(f"   Customer: {self.customer_name}")
        print(f"   Table: sys_generative_ai_log_ext_staging")
        print(f"   Limit: {limit if limit else 'ALL'}")
        print(f"   Columns: {len(columns)}")
        
        start_time = time.time()
        
        try:
            df = self.aide.read_customer_data(
                masked_customer_name=self.customer_name,
                table_name="sys_generative_ai_log_ext_staging",
                columns=columns,
                limit=limit
            )
            
            elapsed = time.time() - start_time
            print(f"✅ Query completed in {elapsed:.2f} seconds")
            print(f"✅ Retrieved {len(df)} records from AIDE")
            
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"❌ Error after {elapsed:.2f} seconds: {str(e)}")
            print(f"❌ Error type: {type(e).__name__}")
            raise
        
        # Filter for Incident summarization only
        df_filtered = df[df['skill_config_id'] == 'Incident summarization'].copy()
        print(f"Filtered to {len(df_filtered)} 'Incident summarization' records")
        
        self.extraction_stats['total_records'] = len(df_filtered)
        
        return df_filtered
    
    def parse_prompt_field(self, prompt_text: str) -> Dict[str, Any]:
        """
        Parse the prompt field to extract incident information.
        Uses multiple extraction strategies for robustness.
        
        Args:
            prompt_text: The raw prompt text
            
        Returns:
            Dictionary with parsed incident data
        """
        incident_data = {}
        extraction_method = []
        
        try:
            # Clean the text
            text = prompt_text.replace("\\n", "\n")
            
            # Extract SHORT_DESCRIPTION (multiple strategies)
            short_desc = self._extract_short_description(text)
            incident_data['short_description'] = short_desc
            if short_desc:
                extraction_method.append('short_description')
            
            # Extract full DESCRIPTION
            description = self._extract_description(text)
            incident_data['description'] = description
            if description:
                extraction_method.append('description')
            
            # Extract PRIORITY (multiple strategies)
            priority = self._extract_priority(text)
            incident_data['priority'] = priority
            if priority:
                extraction_method.append('priority')
            
            # Extract STATE
            state = self._extract_state(text)
            incident_data['state'] = state
            if state:
                extraction_method.append('state')
            
            # Extract Severity
            severity = self._extract_severity(text)
            incident_data['severity'] = severity
            if severity:
                extraction_method.append('severity')
            
            # Extract ACTIVITIES
            activities = self._extract_activities(text)
            incident_data['activities'] = activities
            if activities:
                extraction_method.append('activities')
            
            # Extract Reasoning section (nvidia specific)
            reasoning = self._extract_reasoning(text)
            incident_data['reasoning'] = reasoning
            if reasoning:
                extraction_method.append('reasoning')
            
            # Extract Evidence section (nvidia specific)
            evidence = self._extract_evidence(text)
            incident_data['evidence'] = evidence
            if evidence:
                extraction_method.append('evidence')
            
            # Extract CIs Affected
            cis_affected = self._extract_cis_affected(text)
            incident_data['cis_affected'] = cis_affected
            if cis_affected:
                extraction_method.append('cis_affected')
            
            # Extract Task SLA
            task_sla = self._extract_task_sla(text)
            incident_data['task_sla'] = task_sla
            if task_sla:
                extraction_method.append('task_sla')
            
            # Extract Impacted Service
            impacted_service = self._extract_impacted_service(text)
            incident_data['impacted_service'] = impacted_service
            if impacted_service:
                extraction_method.append('impacted_service')
            
            # Extract Resolution information
            resolution_info = self._extract_resolution_info(text)
            incident_data['resolution_info'] = resolution_info
            if resolution_info:
                extraction_method.append('resolution_info')
            
            # Track which fields were extracted
            self.extraction_stats['extraction_methods'][len(extraction_method)] = \
                self.extraction_stats['extraction_methods'].get(len(extraction_method), 0) + 1
            
            # Track missing fields
            self._track_missing_fields(incident_data)
            
            self.extraction_stats['successfully_parsed'] += 1
            
        except Exception as e:
            print(f"Error parsing prompt: {str(e)}")
            self.extraction_stats['failed_to_parse'] += 1
            incident_data['parsing_error'] = str(e)
        
        return incident_data
    
    def _extract_short_description(self, text: str) -> Optional[str]:
        """Extract short description using multiple strategies."""
        
        # Strategy 1: Look for explicit "Short description of incident"
        pattern1 = r'Short description of incident[,\s:]+provides quick info about the issue:\s*(.+?)(?:\n\s*\n|Description of incident|Severity of incident|$)'
        match = re.search(pattern1, text, re.DOTALL | re.IGNORECASE)
        if match:
            desc = match.group(1).strip()
            # Clean up if it's too long (take first sentence/paragraph)
            if len(desc) > 500:
                # Take first paragraph
                first_para = desc.split('\n\n')[0]
                return first_para.strip()
            return desc
        
        # Strategy 2: Look for "SHORT_DESCRIPTION" marker
        pattern2 = r'SHORT_DESCRIPTION[:\s]*(.+?)(?:\n\s*\n|DESCRIPTION|PRIORITY|$)'
        match = re.search(pattern2, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        
        # Strategy 3: Extract from the beginning after role description
        pattern3 = r'You are (?:an IT Service Agent|a customer service representative)\..*?(?:SHORT_DESCRIPTION|Short description)[^\n]*:\s*(.+?)(?:\n\s*\n|Description|DESCRIPTION|$)'
        match = re.search(pattern3, text, re.DOTALL | re.IGNORECASE)
        if match:
            desc = match.group(1).strip()
            # Take first sentence if too long
            if len(desc) > 500:
                sentences = re.split(r'[.!?]\s+', desc)
                return sentences[0] + '.' if sentences else desc[:500]
            return desc
        
        return None
    
    def _extract_description(self, text: str) -> Optional[str]:
        """Extract full description using multiple strategies."""
        
        # Strategy 1: Look for explicit "Description of incident"
        pattern1 = r'Description of incident[,\s:]+provides detail info about the issue:\s*(.+?)(?:\n\s*Severity of incident|Priority:|Reasoning:|An array of activities|$)'
        match = re.search(pattern1, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Strategy 2: Look for "DESCRIPTION" marker
        pattern2 = r'DESCRIPTION[:\s]*(.+?)(?:\n\s*PRIORITY|PRIORITY:|STATE|Severity of incident|An array of activities|$)'
        match = re.search(pattern2, text, re.DOTALL)
        if match:
            desc = match.group(1).strip()
            # Remove if it's just a placeholder
            if desc and desc not in [',', '.', '-']:
                return desc
        
        # Strategy 3: Extract the main body after short description
        pattern3 = r'Short description.*?:\s*.+?\n\s*\n(.+?)(?:\n\s*Severity of incident|Priority:|Reasoning:|An array of activities|$)'
        match = re.search(pattern3, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        return None
    
    def _extract_priority(self, text: str) -> Optional[str]:
        """Extract priority using multiple strategies."""
        
        # Strategy 1: Look for "Priority: HIGH_PRIORITY" format
        pattern1 = r'Priority:\s*([A-Z_]+)'
        match = re.search(pattern1, text)
        if match:
            return match.group(1).strip()
        
        # Strategy 2: Look for "PRIORITY" marker
        pattern2 = r'PRIORITY[:\s]*([^\n,]+?)(?:\n|,|STATE|$)'
        match = re.search(pattern2, text)
        if match:
            priority = match.group(1).strip()
            # Clean up if it captured extra text
            if 'STATE' not in priority and 'ACTIVITIES' not in priority:
                return priority
        
        # Strategy 3: Extract from severity line
        pattern3 = r'(?:Priority|Urgency)[:\s]*(\d+\s*-\s*[A-Za-z]+|[A-Za-z]+)'
        match = re.search(pattern3, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        return None
    
    def _extract_state(self, text: str) -> Optional[str]:
        """Extract state using multiple strategies."""
        
        # Strategy 1: Look for "STATE" marker
        pattern1 = r'STATE[:\s]*([^\n,]+?)(?:\n|,|ACTIVITIES|Severity|$)'
        match = re.search(pattern1, text)
        if match:
            state = match.group(1).strip()
            # Clean up if it captured extra text
            if 'ACTIVITIES' not in state and len(state) < 50:
                return state
        
        # Strategy 2: Look for state in metadata
        pattern2 = r'(?:State|Status)[:\s]*([A-Za-z\s]+?)(?:\n|$)'
        match = re.search(pattern2, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        return None
    
    def _extract_severity(self, text: str) -> Optional[str]:
        """Extract severity using multiple strategies."""
        
        # Strategy 1: Look for "Severity of incident based on urgency and impact"
        pattern1 = r'Severity of incident based on urgency and impact[:\s]*(\d+\s*-\s*[A-Za-z]+)'
        match = re.search(pattern1, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        # Strategy 2: Look for standalone severity
        pattern2 = r'Severity[:\s]*(\d+\s*-\s*[A-Za-z]+|[A-Za-z]+)'
        match = re.search(pattern2, text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        
        return None
    
    def _extract_activities(self, text: str) -> List[Dict[str, Any]]:
        """Extract activities array from the prompt."""
        activities = []
        
        # Strategy 1: Look for <|ACTIVITY_START|> markers (nvidia format)
        activities_match = re.search(
            r'An array of activities.*?<\|ACTIVITY_START\|>(.*?)(?:Priority:|Reasoning:|Based on the given input|$)',
            text,
            re.DOTALL | re.IGNORECASE
        )
        
        if activities_match:
            activities_text = activities_match.group(1)
            
            # Extract individual activities with creation date
            activity_entries = re.findall(
                r'>Creation date:\s*([^>]+?)\s+(?:work_notes|comments)\s+by\s+(?:system|agent|user)[:\s]+(.+?)(?=>Creation date:|$)',
                activities_text,
                re.DOTALL
            )
            
            for date, content in activity_entries:
                activities.append({
                    'creation_date': date.strip(),
                    'content': content.strip()
                })
        
        # Strategy 2: Look for <![ACTIVITY_START]> markers (cfaprod format)
        if not activities:
            activities_match = re.search(
                r'An array of activities.*?<!\[ACTIVITY_START\]>(.*?)<!\[ACTIVITY_END\]>',
                text,
                re.DOTALL
            )
            
            if activities_match:
                activities_text = activities_match.group(1)
                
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
        
        return activities if activities else None
    
    def _extract_reasoning(self, text: str) -> Optional[str]:
        """Extract reasoning section (nvidia specific)."""
        pattern = r'Reasoning:\s*(.+?)(?:\n\s*Evidence:|Based on the given input|$)'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None
    
    def _extract_evidence(self, text: str) -> Optional[str]:
        """Extract evidence section (nvidia specific)."""
        pattern = r'Evidence:\s*(.+?)(?:\n\s*Based on the given input|Please consider|$)'
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return None
    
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
    
    def _extract_task_sla(self, text: str) -> Optional[List[Dict[str, Any]]]:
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
            sla_data['breached'] = self._extract_field_simple(sla_text, r'SLA Breached\s*:\s*(.+?)(?:\n|$)')
            sla_data['breach_time'] = self._extract_field_simple(sla_text, r'SLA Breach Time\s*:\s*(.+?)(?:\n|$)')
            sla_data['name'] = self._extract_field_simple(sla_text, r'SLA Name\s*:\s*(.+?)(?:\n|$)')
            sla_data['state'] = self._extract_field_simple(sla_text, r'SLA State\s*:\s*(.+?)(?:\n|$)')
            sla_data['relative_time_remaining'] = self._extract_field_simple(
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
        
        # Extract service name if present
        service_name_match = re.search(
            r'The name of the impacted service or configuration item \(CI\)\s*:\s*(.+?)(?:\n|$)',
            service_text
        )
        
        return {
            'raw_text': service_text,
            'service_name': service_name_match.group(1).strip() if service_name_match else None,
            'no_information': 'No information available' in service_text
        }
    
    def _extract_resolution_info(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract resolution information if present."""
        resolution_data = {}
        
        # Extract resolution code
        resolution_code_match = re.search(
            r'The resolution code for the incident\s*:\s*(.+?)(?:\n|$)',
            text
        )
        if resolution_code_match:
            resolution_data['resolution_code'] = resolution_code_match.group(1).strip()
        
        # Extract resolution notes
        resolution_notes_match = re.search(
            r'The resolution notes for the incident provide details about resolution\s*:\s*(.+?)(?:\n(?:Change Expected|Preventive Action|Resolution Level)|$)',
            text,
            re.DOTALL
        )
        if resolution_notes_match:
            resolution_data['resolution_notes'] = resolution_notes_match.group(1).strip()
        
        # Extract change expected
        change_expected_match = re.search(
            r'Change Expected:\s*(.+?)(?:\n|$)',
            text
        )
        if change_expected_match:
            resolution_data['change_expected'] = change_expected_match.group(1).strip()
        
        # Extract preventive action
        preventive_action_match = re.search(
            r'Preventive Action:\s*(.+?)(?:\n|$)',
            text
        )
        if preventive_action_match:
            resolution_data['preventive_action'] = preventive_action_match.group(1).strip()
        
        # Extract resolution level
        resolution_level_match = re.search(
            r'Resolution Level:\s*(.+?)(?:\n|$)',
            text
        )
        if resolution_level_match:
            resolution_data['resolution_level'] = resolution_level_match.group(1).strip()
        
        return resolution_data if resolution_data else None
    
    def _extract_field_simple(self, text: str, pattern: str) -> Optional[str]:
        """Simple field extraction helper."""
        match = re.search(pattern, text)
        if match:
            value = match.group(1).strip()
            return value if value else None
        return None
    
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
        
        # Use tqdm for progress bar
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting incidents", unit="record"):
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
        self._print_extraction_summary()
    
    def _print_extraction_summary(self) -> None:
        """Print extraction summary."""
        print(f"\nExtraction Statistics:")
        print(f"  Total records: {self.extraction_stats['total_records']}")
        print(f"  Successfully parsed: {self.extraction_stats['successfully_parsed']}")
        print(f"  Failed to parse: {self.extraction_stats['failed_to_parse']}")
        
        if self.extraction_stats['missing_fields']:
            print(f"\nMissing fields frequency:")
            for field, count in sorted(self.extraction_stats['missing_fields'].items(), 
                                       key=lambda x: x[1], reverse=True):
                percentage = (count / self.extraction_stats['total_records']) * 100
                print(f"  {field}: {count} ({percentage:.1f}%)")
    
    def print_statistics(self) -> None:
        """Print detailed extraction statistics."""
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
    CUSTOMER_NAME = "nvidia"
    LIMIT = 1000  # Set to None to extract all records, or a number to limit (using 1000 for testing)
    
    # Use absolute path to avoid permission issues
    script_dir = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(script_dir, "extracted_data")
    
    # Create output filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{CUSTOMER_NAME}_incidents_{timestamp}.json"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Initialize extractor
    print("="*60)
    print("INCIDENT DATA EXTRACTION FROM AIDE - NVIDIA")
    print("="*60)
    
    extractor = NvidiaIncidentExtractor(customer_name=CUSTOMER_NAME)
    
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
