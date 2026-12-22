import pandas as pd
import numpy as np
import os
import time
import configparser
import sys

config_file = 'config.conf'

if not os.path.exists(config_file):
    print(f"--> File konfigurasi '{config_file}' tidak ditemukan. Proses dihentikan.")
    sys.exit()

config = configparser.ConfigParser()

try:
    config.read(config_file)
    status_acc = config.get('ACC', 'data').strip().upper()
except Exception as e:
    print(f"--> Gagal membaca section [ACC] atau key 'data' dari {config_file}: {e}")
    sys.exit()

if status_acc == 'DEPO':
    print("--> Status data adalah DEPO. Seluruh proses dalam script ini dilewati.")
    sys.exit()
elif status_acc == 'PST':
    print("--> Status data adalah PST. Melanjutkan proses pembersihan data...")
else:
    print(f"--> Nilai status '{status_acc}' tidak dikenal. Proses dihentikan.")
    sys.exit()

print("--> Proses pembersihan data (cleaning)")

file_path = 'Piutang.xls'

if not os.path.exists(file_path):
    print(f"--> File '{file_path}' tidak ditemukan. Pastikan file ada.")
    sys.exit()

def load_dataset(path):
    try:
        try:
            return pd.read_excel(path, header=None, engine='calamine')
        except (ImportError, ValueError):
            return pd.read_excel(path, header=None)
    except Exception:
        return None

def normalize_header(val):
    return ' '.join(str(val).strip().split()).lower()

def is_empty_series(series):
    return series.isna() | series.astype(str).str.strip().str.lower().isin(['', 'nan', 'none'])

df = load_dataset(file_path)

if df is None:
    print("--> Gagal membaca file Piutang.xls.")
    sys.exit()

column_specs = [
    ('Kode Pelanggan', ['No. Pelanggan', 'NOPEL', 'Kode', 'Kode Pelanggan'], 2),
    ('No. Faktur', ['No. Faktur'], 3),
    ('Tgl Faktur', ['Tgl Faktur'], 5),
    ('Jatuh Tempo', ['Jatuh Tempo'], 9),
    ('Nilai Faktur', ['Nilai Faktur'], 11),
    ('Sisa Piutang', ['Terutang', 'Sisa Piutang'], 14),
    ('Umur JT', ['Umur', 'Umur JT'], 16),
    ('Nama Pelanggan', ['Nama Pelanggan'], 18),
    ('Nama Penjual', ['Nama Penjual', 'Sales'], 20),
    ('Nama Kontak', ['Alamat 1', 'Negara', 'Negara Pelanggan', 'Nama Kontak'], 22)
]

target_headers = {
    normalize_header(name)
    for _, names, _ in column_specs
    for name in names
}
faktur_key = normalize_header('No. Faktur')

best_row = None
best_score = -1
max_scan = min(150, len(df))

for i in range(max_scan):
    row_vals = {normalize_header(df.iat[i, j]) for j in range(len(df.columns))}
    matched = row_vals & target_headers
    if faktur_key in matched and len(matched) > best_score:
        best_score = len(matched)
        best_row = i

if best_row is None:
    for i in range(max_scan):
        row_vals = {normalize_header(df.iat[i, j]) for j in range(len(df.columns))}
        matched = row_vals & target_headers
        if len(matched) >= 2 and len(matched) > best_score:
            best_score = len(matched)
            best_row = i

header_row = best_row if best_row is not None else 3
if header_row >= len(df):
    header_row = 0

header_map = {}
for j in range(len(df.columns)):
    val = normalize_header(df.iat[header_row, j])
    if val in target_headers and val not in header_map:
        header_map[val] = j

for i in range(header_row - 1, -1, -1):
    for j in range(len(df.columns)):
        val = normalize_header(df.iat[i, j])
        if val in target_headers and val not in header_map:
            header_map[val] = j

df_data = df.iloc[header_row + 1:].copy()

def get_col_data(header_names, fallback_idx=None):
    result = None
    for name in header_names:
        key = normalize_header(name)
        if key in header_map:
            series = df_data.iloc[:, header_map[key]]
            if result is None:
                result = series.copy()
            else:
                result = result.where(~is_empty_series(result), series)
    if result is None and fallback_idx is not None and fallback_idx < len(df_data.columns):
        result = df_data.iloc[:, fallback_idx].copy()
    if result is None:
        return pd.Series(np.nan, index=df_data.index)
    return result

df_clean = pd.DataFrame({
    col_name: get_col_data(names, fallback_idx)
    for col_name, names, fallback_idx in column_specs
})

df_clean['Kode Pelanggan'] = df_clean['Kode Pelanggan'].mask(
    is_empty_series(df_clean['Kode Pelanggan']), np.nan
).ffill()
df_clean = df_clean.loc[~is_empty_series(df_clean['No. Faktur'])].copy()

def format_clean(val):
    if pd.isna(val):
        return ""
    s = str(val)
    if s.endswith('.0'):
        return s[:-2]
    if s.endswith(',00'):
        return s[:-3]
    return s

cols_to_clean = ['Kode Pelanggan', 'Nilai Faktur', 'Sisa Piutang']
for col in cols_to_clean:
    df_clean[col] = df_clean[col].apply(format_clean)

indo_months_in = {
    'Jan': 'Jan', 'Feb': 'Feb', 'Mar': 'Mar', 'Apr': 'Apr', 'Mei': 'May', 'Jun': 'Jun',
    'Jul': 'Jul', 'Agu': 'Aug', 'Sep': 'Sep', 'Okt': 'Oct', 'Nop': 'Nov', 'Des': 'Dec',
    'Peb': 'Feb', 'Ags': 'Aug', 'Agt': 'Aug',
    'jan': 'Jan', 'feb': 'Feb', 'mar': 'Mar', 'apr': 'Apr', 'mei': 'May', 'jun': 'Jun',
    'jul': 'Jul', 'agu': 'Aug', 'ags': 'Aug', 'agt': 'Aug', 'sep': 'Sep', 'okt': 'Oct', 'nop': 'Nov',
    'nov': 'Nov', 'des': 'Dec'
}

def clean_and_format_date(x):
    if pd.isna(x) or str(x).strip() == '':
        return None
    date_str = str(x)
    for indo, eng in indo_months_in.items():
        if indo in date_str:
            date_str = date_str.replace(indo, eng)
            break
    try:
        return pd.to_datetime(date_str, dayfirst=True, errors='coerce')
    except Exception:
        return None

df_clean['Tgl Faktur'] = df_clean['Tgl Faktur'].apply(clean_and_format_date)
df_clean['Jatuh Tempo'] = df_clean['Jatuh Tempo'].apply(clean_and_format_date)

if 'Tgl Faktur' in df_clean.columns:
    idx_tgl = df_clean.columns.get_loc('Tgl Faktur')
    df_clean.insert(idx_tgl + 1, 'SS', '')

if 'Jatuh Tempo' in df_clean.columns:
    idx_jt = df_clean.columns.get_loc('Jatuh Tempo')
    df_clean.insert(idx_jt + 1, 'SS', '', allow_duplicates=True)

df_clean = df_clean.reset_index(drop=True)

output_filename = "ARClean_temp.xlsx"

print("--> Proses menyimpan data ke ARClean_temp.xlsx")
try:
    df_clean.to_excel(output_filename, index=False)
    print(f"--> Data bersih siap ({len(df_clean)} baris) dan disimpan di {output_filename}.")
except Exception as e:
    print(f"--> Terjadi error saat menyimpan: {e}")

print("--> Menghapus file asli")
time.sleep(1)
try:
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"--> Berhasil menghapus: {file_path}")
except Exception as e:
    print(f"--> Gagal menghapus {file_path}: {e}")

print("--> Semua proses selesai!")