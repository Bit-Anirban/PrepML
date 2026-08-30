import pandas as pd

def get_scaling_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Analyzes numerical columns and recommends scaling based on variance and magnitude."""
    num_cols = df.select_dtypes(include=['number']).columns
    recs = []
    
    for col in num_cols:
        std = df[col].std()
        c_max = df[col].max()
        c_min = df[col].min()
        mean = df[col].mean()
        skewness = df[col].skew()
        kurtosis = df[col].kurtosis()
        
        recs.append({
            "Column": col,
            "Min": round(c_min, 2),
            "Max": round(c_max, 2),
            "Std Dev": round(std, 2),
            "Mean" : round(mean, 2),
            "Skewness" : round(skewness, 2),
            "Kurtosis" : round(kurtosis, 2)
        })
        
    return pd.DataFrame(recs)
def apply_scaling(engine, col: str, method: str):
    """Applies scikit-learn scaling, overwrites the original column, and groups imports cleanly."""
    if method == "Min-Max Normalization (0 to 1)":
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        
        # 1. Apply the math to the live DataFrame
        engine.clean_df[col] = scaler.fit_transform(engine.clean_df[[col]])
        
        # 2. Smart Injection (Find where imports end to group them together)
        import_stmt = "from sklearn.preprocessing import MinMaxScaler"
        init_stmt = "minmax_scaler = MinMaxScaler()"
        
        if import_stmt not in engine.audit_log:
            insert_idx = 0
            for i, line in enumerate(engine.audit_log):
                # Look for the last line that is an import
                if line.startswith("import ") or line.startswith("from "):
                    insert_idx = i + 1
                    
            engine.audit_log.insert(insert_idx, import_stmt)
            engine.audit_log.insert(insert_idx + 1, init_stmt)
            
        # 3. Log the actual operation
        engine.log_action(f"# Min-Max Normalization for {col} (In-Place)\n"
                          f"df['{col}'] = minmax_scaler.fit_transform(df[['{col}']])")
                              
    elif method == "Standardization (Z-Score)":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        
        # 1. Apply the math to the live DataFrame
        engine.clean_df[col] = scaler.fit_transform(engine.clean_df[[col]])
        
        # 2. Smart Injection (Find where imports end to group them together)
        import_stmt = "from sklearn.preprocessing import StandardScaler"
        init_stmt = "std_scaler = StandardScaler()"
        
        if import_stmt not in engine.audit_log:
            insert_idx = 0
            for i, line in enumerate(engine.audit_log):
                # Look for the last line that is an import
                if line.startswith("import ") or line.startswith("from "):
                    insert_idx = i + 1
                    
            engine.audit_log.insert(insert_idx, import_stmt)
            engine.audit_log.insert(insert_idx + 1, init_stmt)
            
        # 3. Log the actual operation
        engine.log_action(f"# Z-Score Standardization for {col} (In-Place)\n"
                          f"df['{col}'] = std_scaler.fit_transform(df[['{col}']])")

def apply_transform(engine, col: str, method: str):
    """Applies transformations like log, Box-Cox and Yeo-Johnson"""
    
    if method == 'Log':
        from sklearn.preprocessing import FunctionTransformer
        import numpy as np
        
        log_transformer = FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
        engine.clean_df[col] = log_transformer.fit_transform(engine.clean_df[[col]])

        # FIXED: Added numpy import to the audit log strings
        import_stmt= "from sklearn.preprocessing import FunctionTransformer"
        init_stmt = "log_transformer = FunctionTransformer(func=np.log1p, inverse_func=np.expm1)"

        if import_stmt not in engine.audit_log:
            insert_idx = 0
            for i, line in enumerate(engine.audit_log):
                if line.startswith("import ") or line.startswith("from "):
                    insert_idx = i + 1
                    
            engine.audit_log.insert(insert_idx, init_stmt)
            engine.audit_log.insert(insert_idx, import_stmt)
            
        engine.log_action(f"# Log Transformation for {col} (In-Place)\n"
                          f"df['{col}'] = log_transformer.fit_transform(df[['{col}']])")


    elif method in ['Box-Cox', 'Yeo-Johnson']:
        from sklearn.preprocessing import PowerTransformer
        
        method_str = method.lower()
        var_name = "pt_boxcox" if method == "Box-Cox" else "pt_yeo"
        
        # FIXED: Raise ValueError instead of silent return so Streamlit can display st.error()
        if method == 'Box-Cox' and (engine.clean_df[col] <= 0).any():
            raise ValueError(f"Box-Cox requires strictly positive data (>0). Column '{col}' contains zero or negative values. Please use Yeo-Johnson instead.")
            
        pt = PowerTransformer(method=method_str)
        engine.clean_df[col] = pt.fit_transform(engine.clean_df[[col]])
        
        import_stmt = "from sklearn.preprocessing import PowerTransformer"
        init_stmt = f"{var_name} = PowerTransformer(method='{method_str}')"
        
        insert_idx = 0
        for i, line in enumerate(engine.audit_log):
            if line.startswith("import ") or line.startswith("from "):
                insert_idx = i + 1
                
        if import_stmt not in engine.audit_log:
            engine.audit_log.insert(insert_idx, import_stmt)
            insert_idx += 1 
            
        if init_stmt not in engine.audit_log:
            engine.audit_log.insert(insert_idx, init_stmt)
            
        engine.log_action(f"# {method} Transformation for {col} (In-Place)\n"
                          f"df['{col}'] = {var_name}.fit_transform(df[['{col}']])")