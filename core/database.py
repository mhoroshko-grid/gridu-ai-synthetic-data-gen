import os
import pandas as pd
from sqlalchemy import create_engine


class DatabaseManager:
    def __init__(self):
        self.engine = create_engine(os.getenv("DB_URL"))

    def save_table(self, df, table_name):
        df.to_sql(table_name.lower(), self.engine, if_exists="replace", index=False)

    def query_table(self, table_name):
        return pd.read_sql(f"SELECT * FROM {table_name}", self.engine)

    def execute_raw_sql(self, sql):
        return pd.read_sql(sql, self.engine)
