import subprocess
import requests
import sys
import os
import time
import signal
from pathlib import Path

# Base directory of this script
BASE_DIR = Path(__file__).parent.resolve()

# Helper to run a command and stream output
def run_cmd(cmd, cwd=None):
    # Default to BASE_DIR if not specified
    if cwd is None:
        cwd = BASE_DIR
    print(f"Running: {cmd} (cwd={cwd})")
    result = subprocess.run(cmd, cwd=cwd, shell=True, text=True, capture_output=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

# 1. Initialise the database (fallback to SQLite if needed)
# The project ships with a .env file; ensure it points to SQLite
env_path = BASE_DIR / '.env'
if env_path.is_file():
    # replace any existing POSTGRES_URL with SQLite fallback
    txt = env_path.read_text()
    if 'POSTGRES_URL' in txt:
        txt = '\n'.join(
            line if not line.startswith('POSTGRES_URL') else 'POSTGRES_URL=sqlite:///finintel.db'
            for line in txt.splitlines()
        )
        env_path.write_text(txt)
        print('Patched .env to use SQLite')
else:
    print('.env not found – proceeding with defaults')

# 2. Run DB initialisation script if present
if (BASE_DIR / 'init_db.py').is_file():
    run_cmd('python init_db.py')
else:
    print('init_db.py not found – skipping DB init')

# 3. Run Yahoo ETL (required)
if (BASE_DIR / 'run_yahoo_etl.py').is_file():
    run_cmd('python run_yahoo_etl.py')
else:
    print('run_yahoo_etl.py not found – aborting')
    sys.exit(1)

# 4. Optionally run FRED ETL (if file exists)
if (BASE_DIR / 'run_fred_etl.py').is_file():
    run_cmd('python run_fred_etl.py')
else:
    print('run_fred_etl.py not found – skipping')

# After starting the Dash server, wait for it to be ready
print('Starting Dash server...')
server_proc = subprocess.Popen(
    ['python', str(BASE_DIR / 'src/dashboard/app.py')],
    cwd=BASE_DIR,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
# Wait for server to become reachable (max 30 seconds)
import requests, time
server_url = f'http://127.0.0.1:{settings.dashboard.port}/chat'
for i in range(30):
    try:
        resp = requests.get(server_url)
        if resp.status_code == 200:
            print('Dash server is up')
            break
    except Exception:
        pass
    time.sleep(1)
else:
    print('[WARN] Dash server did not become reachable in time')
# Continue with Selenium test as before (server already started and reachable)

# 6. Simple Selenium test to verify the chat page works
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
except ImportError:
    print('Selenium not installed – installing now')
    run_cmd('pip install selenium')
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

chrome_options = Options()
chrome_options.add_argument('--headless')
chrome_options.add_argument('--no-sandbox')
chrome_options.add_argument('--disable-gpu')
# Use webdriver_manager to auto‑download a matching ChromeDriver
try:
    from webdriver_manager.chrome import ChromeDriverManager
except ImportError:
    print('webdriver-manager not installed – installing now')
    run_cmd('pip install webdriver-manager')
    from webdriver_manager.chrome import ChromeDriverManager

from selenium.webdriver.chrome.service import Service
service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service, options=chrome_options)
try:
    driver.get(f'http://127.0.0.1:{settings.dashboard.port}/chat')
    # Wait for the input box (use ID selector for dcc.Input)
    input_box = WebDriverWait(driver, 15).until(
        EC.presence_of_element_located((By.ID, "chat-input"))
    )
    input_box.send_keys('Hello')
    # Find and click the send button (assumes a button with type=submit)
    send_btn = driver.find_element(By.XPATH, "//button[@type='submit']")
    send_btn.click()
    # Wait for a response element to appear
    WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.XPATH, "//div[contains(@class, 'chat-response') or contains(text(), 'Hello')]"))
    )
    print('[PASS] Chat UI responded')
except Exception as e:
    print(f'[FAIL] Chat UI test failed: {e}', file=sys.stderr)
finally:
    driver.quit()

# 7. Shut down the server process
print('Shutting down Dash server...')
if server_proc.poll() is None:
    # send termination signal
    if os.name == 'nt':
        server_proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        server_proc.terminate()
    try:
        server_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server_proc.kill()
print('Done')
import sys
import os
import time
import signal
from pathlib import Path

# Helper to run a command and stream output
def run_cmd(cmd, cwd=None):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, cwd=cwd, shell=True, text=True, capture_output=True)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

# 1. Initialise the database (fallback to SQLite if needed)
# The project ships with a .env file; ensure it points to SQLite
env_path = Path('.env')
if env_path.is_file():
    # replace any existing POSTGRES_URL with SQLite fallback
    txt = env_path.read_text()
    if 'POSTGRES_URL' in txt:
        txt = '\n'.join(
            line if not line.startswith('POSTGRES_URL') else 'POSTGRES_URL=sqlite:///finintel.db'
            for line in txt.splitlines()
        )
        env_path.write_text(txt)
        print('Patched .env to use SQLite')
else:
    print('.env not found – proceeding with defaults')

# 2. Run DB initialisation script if present
if Path('init_db.py').is_file():
    run_cmd('python init_db.py')
else:
    print('init_db.py not found – skipping DB init')

# 3. Run Yahoo ETL (required)
if Path('run_yahoo_etl.py').is_file():
    run_cmd('python run_yahoo_etl.py')
else:
    print('run_yahoo_etl.py not found – aborting')
    sys.exit(1)

# 4. Optionally run FRED ETL (if file exists)
if Path('run_fred_etl.py').is_file():
    run_cmd('python run_fred_etl.py')
else:
    print('run_fred_etl.py not found – skipping')

# After starting the Dash server, wait for it to be ready
print('Starting Dash server...')
server_proc = subprocess.Popen(
    ['python', str(BASE_DIR / 'src/dashboard/app.py')],
    cwd=BASE_DIR,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
# Wait for server to become reachable (max 30 seconds)
import requests, time
server_url = f'http://127.0.0.1:{settings.dashboard.port}/chat'
for i in range(30):
    try:
        resp = requests.get(server_url)
        if resp.status_code == 200:
            print('Dash server is up')
            break
    except Exception:
        pass
    time.sleep(1)
else:
    print('[WARN] Dash server did not become reachable in time')
# Continue with Selenium test as before
# The entry point is src/dashboard/app.py
print('Starting Dash server...')
server_proc = subprocess.Popen(
    ['python', 'src/dashboard/app.py'],
    cwd=os.getcwd(),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
# Give the server a few seconds to start
time.sleep(5)

# 6. Simple Selenium test to verify the chat page works
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
except ImportError:
    print('Selenium not installed – installing now')
    run_cmd('pip install selenium')
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

chrome_options = Options()
chrome_options.add_argument('--headless')
chrome_options.add_argument('--no-sandbox')
chrome_options.add_argument('--disable-gpu')
# Adjust path to chromedriver if needed – assumes chromedriver is on PATH
# Use webdriver_manager to auto‑download a matching ChromeDriver
try:
    from webdriver_manager.chrome import ChromeDriverManager
except ImportError:
    print('webdriver-manager not installed – installing now')
    run_cmd('pip install webdriver-manager')
    from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
service = Service(ChromeDriverManager().install())
driver = webdriver.Chrome(service=service, options=chrome_options)
try:
    driver.get(f'http://127.0.0.1:{settings.dashboard.port}/chat')
    # Wait for the input box (use ID selector for dcc.Input)
    input_box = WebDriverWait(driver, 15).until(
        EC.presence_of_element_located((By.ID, "chat-input"))
    )
    input_box.send_keys('Hello')
    # Find and click the send button (assumes a button with type=submit)
    send_btn = driver.find_element(By.XPATH, "//button[@type='submit']")
    send_btn.click()
    # Wait for a response element to appear
    WebDriverWait(driver, 20).until(
        EC.presence_of_element_located((By.XPATH, "//div[contains(@class, 'chat-response') or contains(text(), 'Hello')]") )
    )
    print('[PASS] Chat UI responded')
except Exception as e:
    print(f'[FAIL] Chat UI test failed: {e}', file=sys.stderr)
finally:
    driver.quit()

# 7. Shut down the server process
print('Shutting down Dash server...')
if server_proc.poll() is None:
    # send termination signal
    if os.name == 'nt':
        server_proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        server_proc.terminate()
    try:
        server_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        server_proc.kill()
print('Done')
