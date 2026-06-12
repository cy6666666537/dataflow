"""File-based Data Reader."""

import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)


class FileReader:
    """Read data from various file formats."""

    @staticmethod
    def read_csv(filepath: str, **kwargs) -> pd.DataFrame:
        """Read CSV file."""
        logger.info(f"Reading CSV: {filepath}")
        return pd.read_csv(filepath, **kwargs)

    @staticmethod
    def read_excel(filepath: str, sheet_name: int = 0, **kwargs) -> pd.DataFrame:
        """Read Excel file."""
        logger.info(f"Reading Excel: {filepath}")
        return pd.read_excel(filepath, sheet_name=sheet_name, **kwargs)

    @staticmethod
    def read_json(filepath: str, **kwargs) -> pd.DataFrame:
        """Read JSON file."""
        logger.info(f"Reading JSON: {filepath}")
        return pd.read_json(filepath, **kwargs)

    @staticmethod
    def read_parquet(filepath: str, **kwargs) -> pd.DataFrame:
        """Read Parquet file."""
        logger.info(f"Reading Parquet: {filepath}")
        return pd.read_parquet(filepath, **kwargs)

    @staticmethod
    def read_sql(query: str, connection, **kwargs) -> pd.DataFrame:
        """Read from SQL database."""
        logger.info(f"Executing SQL query")
        return pd.read_sql(query, connection, **kwargs)

    @staticmethod
    def read_multiple_csv(directory: str, pattern: str = "*.csv", **kwargs) -> pd.DataFrame:
        """Read and combine multiple CSV files."""
        import glob
        files = glob.glob(os.path.join(directory, pattern))
        logger.info(f"Reading {len(files)} files from {directory}")
        
        dataframes = [pd.read_csv(f, **kwargs) for f in files]
        return pd.concat(dataframes, ignore_index=True)

    @staticmethod
    def read_sql_table(table_name: str, connection, schema: str = None, **kwargs) -> pd.DataFrame:
        """Read entire SQL table."""
        logger.info(f"Reading SQL table: {table_name}")
        return pd.read_sql_table(table_name, connection, schema=schema, **kwargs)

    @staticmethod
    def read_sql_query(query: str, connection, **kwargs) -> pd.DataFrame:
        """Execute SQL query and return DataFrame."""
        logger.info(f"Executing SQL query")
        return pd.read_sql_query(query, connection, **kwargs)
