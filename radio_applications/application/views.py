from django.shortcuts import render,redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.contrib.auth import login ,logout,authenticate
from django.core.files.storage import default_storage


import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import os
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB
import os
import joblib
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from django.shortcuts import render, redirect
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.http import JsonResponse, HttpResponseBadRequest
from django.views.decorators.http import require_http_methods
import json
from django.views.decorators.http import require_GET, require_POST


# Required for plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Declare label list (used in your classification report & confusion matrix)
labels = ['benign', 'defacement', 'malware', 'phishing']

# Create your views here.
def home(request):
    return render(request,'Home.html')

from django.shortcuts import render

def about(request):
    return render(request, 'about.html')

@require_GET
def api_about_content(request):
    """
    Return the about inner HTML as JSON so client-side poller can replace it.
    The partial template should contain only the content inside #about-content.
    """
    try:
        # Render the same partial the page uses (templates/partials/_about_content.html)
        html = render_to_string('partials/_about_content.html', request=request)
    except Exception as e:
        # If the partial cannot be found, return an error so you can debug
        raise Http404("About partial not found: " + str(e))

    # make a simple content hash server-side
    content_hash = str(abs(hash(html)) % (10**16))
    return JsonResponse({
        'html': html,
        'contentHash': content_hash,
        'updatedAt': timezone.now().isoformat()
    })


# Path to uploaded logo file (server local path)
LOGO_PATH = "/mnt/data/cad5990b-fe76-4bcc-8432-a12c7a3dea2d.png"

def register(request):
    """
    Supports:
      - normal POST form submissions -> redirects + django messages
      - AJAX/JSON POST -> returns JsonResponse
    """
    if request.method == "GET":
        return render(request, "register.html", {"logo_url": LOGO_PATH})

    # POST
    # Accept either JSON body (AJAX) or standard form POST
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except Exception:
        payload = request.POST.dict()

    first_name = payload.get("name", "").strip()
    email = payload.get("email", "").strip()
    username = payload.get("username", "").strip()
    password = payload.get("password", "")
    confirmation_password = payload.get("cnfm_password", "")
    select_user = payload.get("role", "user")
    is_staff_flag = True if select_user == "admin" else False

    # Basic validation
    if not first_name or not email or not username or not password:
        msg = "Please fill all required fields."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    if password != confirmation_password:
        msg = "Passwords do not match."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    # Unique checks
    if User.objects.filter(username=username).exists():
        msg = "Username already exists, please choose a different one."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    if User.objects.filter(email=email).exists():
        msg = "Email already exists, please choose a different one."
        if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
            return JsonResponse({"success": False, "message": msg}, status=400)
        messages.error(request, msg)
        return redirect("register")

    # Create user
    user = User.objects.create_user(
        username=username,
        password=password,
        email=email,
        first_name=first_name,
    )
    # set staff flag if admin selected
    user.is_staff = is_staff_flag
    user.save()

    # If AJAX, return JSON success
    if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
        return JsonResponse({"success": True, "message": "Registration successful. You can now log in."})

    # Normal flow
    messages.success(request, "Registration successful. Please log in.")
    return redirect("login")


@require_http_methods(["GET", "POST"])
def login_view(request):
    """
    Real-time login:
      - Normal POST → redirects with messages
      - AJAX/JSON POST → returns JSON {success, message}
      - GET → renders login page with logo_url
    """
    # GET request → render login page
    if request.method == "GET":
        return render(request, "login.html", {"logo_url": LOGO_PATH})

    # POST request → detect JSON or normal form
    try:
        payload = json.loads(request.body.decode("utf-8"))
        is_json = True
    except Exception:
        payload = request.POST.dict()
        is_json = False

    username = payload.get("username", "").strip()
    password = payload.get("password", "")

    # Validate fields
    if not username or not password:
        msg = "Please enter both username and password."
        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": False, "message": msg}, status=400)

        messages.error(request, msg)
        return redirect("login")

    # Authenticate user
    user = authenticate(username=username, password=password)

    if user is not None:
        # Django login
        login(request, user)

        # AJAX success
        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": True, "message": "Login successful."})

        # Normal success
        messages.success(request, "Login successful.")
        return redirect("/")

    else:
        # Invalid credentials
        msg = "Invalid username or password."

        if is_json or request.headers.get("x-requested-with") == "XMLHttpRequest":
            return JsonResponse({"success": False, "message": msg}, status=400)

        messages.error(request, msg)
        return redirect("login")


@require_http_methods(["POST", "GET"])
def logout_view(request):
    """
    Logout and redirect to login page. If called via AJAX we still return JSON success.
    """
    logout(request)
    if request.headers.get("x-requested-with") == "XMLHttpRequest" or request.content_type == "application/json":
        return JsonResponse({"success": True, "message": "Logged out."})
    return redirect("login")

# your_app/views.py
from django.http import JsonResponse
from django.template.loader import render_to_string
from django.utils import timezone

def api_latest_prediction(request):
    """
    Return latest prediction block as JSON.
    Expected response: { "html": "<div>...</div>", "updatedAt": "..." }
    You should replace the placeholder logic with your real prediction retrieval.
    """
    # TODO: Replace this with your actual prediction retrieval logic
    # e.g. latest_prediction_html = get_latest_prediction_html_from_db_or_cache()
    # For now we'll render a template partial or use a placeholder string.

    # Option A: if you have a partial template 'partials/prediction_partial.html'
    #   latest_html = render_to_string('partials/prediction_partial.html', {'predict': your_prediction_data})

    # Option B: simple placeholder
    latest_html = "<div style='padding:10px'>No live prediction available at the moment.</div>"

    payload = {
        "html": latest_html,
        "updatedAt": timezone.now().isoformat()
    }
    return JsonResponse(payload)



import os

# Ensure 'static/images' directory exists
os.makedirs(os.path.join('static', 'images'), exist_ok=True)
chart_path = os.path.join('static', 'images', 'performance_chart.png')


from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# Global variables
X = y = df = None
le = LabelEncoder()
labels = ['benign', 'defacement', 'malware', 'phishing']

# ----------------- UPLOAD FUNCTION -----------------
# application/views.py  -- replace your Upload_data with this
import pandas as pd
from django.shortcuts import render
from django.core.files.storage import default_storage
from pathlib import Path
import joblib
import os

# We'll store the uploaded global df in memory (for dev). In production persist to DB/files.
UPLOAD_CACHE = Path("uploaded")
UPLOAD_CACHE.mkdir(exist_ok=True)

# application/views.py
import pandas as pd
from pathlib import Path
from django.shortcuts import render
from django.conf import settings
import os

# Save uploads under project_dir/uploaded (dev only)
UPLOAD_DIR = Path(settings.BASE_DIR) / "uploaded"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def Upload_data(request):
    """
    Upload CSV (input name must be 'file'). Saves to uploaded/latest_uploaded.csv and
    loads it into global `df` for later Split_data and training.
    """
    global df

    if request.method == 'POST':
        uploaded_file = request.FILES.get('file')
        if not uploaded_file:
            return render(request, "prediction.html", {"error": "No file uploaded — ensure input name='file' and enctype set."})

        # size guard (optional)
        max_mb = 200
        if uploaded_file.size > max_mb * 1024 * 1024:
            return render(request, "prediction.html", {"error": f"File too large (> {max_mb} MB)."})

        dest = UPLOAD_DIR / "latest_uploaded.csv"
        try:
            # write in chunks
            with open(dest, "wb") as f:
                for chunk in uploaded_file.chunks():
                    f.write(chunk)
        except Exception as e:
            return render(request, "prediction.html", {"error": f"Failed to save file: {e}"})

        # try reading with utf-8 then latin1
        try:
            df_local = pd.read_csv(dest, low_memory=False)
        except Exception:
            try:
                df_local = pd.read_csv(dest, encoding='latin1', low_memory=False)
            except Exception as e:
                return render(request, "prediction.html", {"error": f"Failed to parse CSV: {e}"})

        # normalize column names
        df_local.columns = df_local.columns.astype(str).str.strip().str.lower()

        # set global df
        df = df_local.copy()

        cols = df.columns.tolist()
        return render(request, "prediction.html", {"message": f"Uploaded OK — columns: {cols}", "columns": cols})

    # GET -> render upload form
    return render(request, "prediction.html", {"upload": True})

from django.http import JsonResponse

def upload_debug(request):
    info = {}
    info['upload_dir'] = str(UPLOAD_DIR)
    info['files'] = [p.name for p in UPLOAD_DIR.glob("*")]
    info['has_df'] = 'df' in globals() and df is not None
    if info['has_df']:
        try:
            info['df_shape'] = df.shape
            info['df_head'] = df.head(5).to_dict(orient='records')
            info['columns'] = df.columns.tolist()
        except Exception as e:
            info['df_error'] = str(e)
    return JsonResponse(info)


# application/views.py -- replace Split_data with this
import re
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path
import joblib

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)
UPLOAD_CACHE = Path("uploaded")

def Split_data(request):
    """
    Compute URL-engineered features, label-encode, and produce:
      - x_train_feat, x_test_feat, y_train_feat, y_test_feat  (dataframes/series for classical models)
      - x_train_urls, x_test_urls, y_train_raw, y_test_raw    (lists/arrays for DL)
    """
    global df
    global x_train_feat, x_test_feat, y_train_feat, y_test_feat
    global x_train_urls, x_test_urls, y_train_raw, y_test_raw
    global label_encoder

    # ensure df is present; if not, try to load saved uploaded copy
    if 'df' not in globals() or df is None:
        fallback = UPLOAD_CACHE / "latest_uploaded.csv"
        if fallback.exists():
            df = pd.read_csv(fallback, low_memory=False)
            df.columns = df.columns.astype(str).str.strip().str.lower()
        else:
            return render(request, 'prediction.html', {'error': 'No dataset uploaded yet. Please upload first.'})

    # ensure url column exists (try common alternatives)
    if 'url' not in df.columns:
        # attempt to auto-detect a likely url column
        candidates = [c for c in df.columns if 'url' in c]
        if candidates:
            url_col = candidates[0]
            df = df.rename(columns={url_col: 'url'})
        else:
            return render(request, 'prediction.html', {'error': 'No `url` column found in dataset. Please check column names.'})

    # normalize url column
    df['url'] = df['url'].astype(str).str.lower().str.strip()

    # compute features (always create/overwrite to avoid KeyError)
    df['url_length'] = df['url'].apply(len)
    df['num_digits'] = df['url'].apply(lambda x: sum(c.isdigit() for c in x))
    df['num_special'] = df['url'].apply(lambda x: sum(not c.isalnum() for c in x))
    df['num_dots'] = df['url'].apply(lambda x: x.count('.'))
    df['num_slash'] = df['url'].apply(lambda x: x.count('/'))
    df['contains_https'] = df['url'].apply(lambda x: 1 if "https" in x else 0)
    df['contains_ip'] = df['url'].apply(lambda x: 1 if re.match(r'^\d+\.\d+\.\d+\.\d+', x) else 0)

    # ensure type/label exists
    if 'type' not in df.columns:
        # try common alternatives
        for alt in ['label', 'class', 'target']:
            if alt in df.columns:
                df = df.rename(columns={alt: 'type'})
                break
    if 'type' not in df.columns:
        return render(request, 'prediction.html', {'error': 'No `type` label column found. Expected column name `type`.'})

    # encode labels and save encoder
    label_encoder = LabelEncoder()
    df['type'] = df['type'].astype(str)  # ensure string
    df['type_encoded'] = label_encoder.fit_transform(df['type'])
    joblib.dump(label_encoder, MODEL_DIR / "labelenc_small.pkl")

    # create feature matrix
    feature_cols = ['url_length', 'num_digits', 'num_special', 'num_dots', 'num_slash', 'contains_https', 'contains_ip']
    X_feat = df[feature_cols]
    y_feat = df['type_encoded']

    # prepare URL arrays for DL
    X_urls = df['url'].astype(str).values
    y_raw = df['type'].astype(str).values

    # stratified split (indices) so both representations align
    try:
        idx = np.arange(len(df))
        idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y_feat)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Stratified split failed: {e}'})

    # classical feature splits (dataframes)
    x_train_feat = X_feat.iloc[idx_train].reset_index(drop=True)
    x_test_feat = X_feat.iloc[idx_test].reset_index(drop=True)
    y_train_feat = y_feat.iloc[idx_train].reset_index(drop=True)
    y_test_feat = y_feat.iloc[idx_test].reset_index(drop=True)

    # URL/text splits (lists)
    x_train_urls = X_urls[idx_train].tolist()
    x_test_urls = X_urls[idx_test].tolist()
    y_train_raw = y_raw[idx_train].tolist()
    y_test_raw = y_raw[idx_test].tolist()

    # store cleaned df globally
    df = df.reset_index(drop=True)

    # return preview
    outdata = x_train_feat.head(10)
    return render(request, 'prediction.html', {
        'split': outdata.to_html(classes='table table-striped', index=False),
        'train_shape': x_train_feat.shape,
        'test_shape': x_test_feat.shape,
        'message': 'Split completed successfully.'
    })

precision = []
recall = []
fscore = []
accuracy = []
#function to calculate various metrics such as accuracy, precision etc
def calculateMetrics(algorithm, testY,predict):
    labels = ['benign', 'defacement', 'malware', 'phishing']
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100 
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    print(algorithm+' Accuracy    : '+str(a))
    print(algorithm+' Precision   : '+str(p))
    print(algorithm+' Recall      : '+str(r))
    print(algorithm+' FSCORE      : '+str(f))
    report=classification_report(predict, testY,target_names=labels)
    print('\n',algorithm+" classification report\n",report)
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="Blues" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()
        
        

import os
import joblib
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from django.shortcuts import render

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

def train_bilstm_view(request):
    """
    Robust Bi-LSTM training view. Uses globals created by Split_data:
      x_train_urls, x_test_urls, y_train_raw, y_test_raw
    Falls back to splitting df['url'] if those globals don't exist.
    """
    global x_train_urls, x_test_urls, y_train_raw, y_test_raw
    global accuracy, precision, recall, fscore

    # quick guard: ensure we have text data available
    try:
        # prefer existing prepared globals
        if 'x_train_urls' in globals() and 'x_test_urls' in globals() and x_train_urls and x_test_urls:
            Xtr_text = np.array(x_train_urls).astype(str)
            Xte_text = np.array(x_test_urls).astype(str)
            ytr_raw = np.array(y_train_raw).astype(str)
            yte_raw = np.array(y_test_raw).astype(str)
        else:
            # fallback split from df
            if 'df' in globals() and 'url' in df.columns and 'type' in df.columns:
                from sklearn.model_selection import train_test_split
                X = df['url'].astype(str).values
                y = df['type'].astype(str).values
                Xtr_text, Xte_text, ytr_raw, yte_raw = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                Xtr_text = np.array(Xtr_text).astype(str)
                Xte_text = np.array(Xte_text).astype(str)
                ytr_raw = np.array(ytr_raw).astype(str)
                yte_raw = np.array(yte_raw).astype(str)
            else:
                return render(request, 'prediction.html', {'error': 'No URL/text data available. Run Split_data first.'})
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Error preparing text splits: {e}'})

    # config (match your notebook)
    MAX_LEN = 150
    EMBED = 32
    LSTM_UNITS = 64
    BATCH = 128
    EPOCHS = 5
    PATIENCE = 2

    # Label encoder: load or fit & save
    LE_FILE = MODEL_DIR / "labelenc_small.pkl"
    try:
        if LE_FILE.exists():
            le = joblib.load(LE_FILE)
        else:
            le = LabelEncoder().fit(ytr_raw)
            joblib.dump(le, LE_FILE)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Label encoder error: {e}'})

    # transform targets
    y_train_enc = le.transform(ytr_raw)
    y_test_enc  = le.transform(yte_raw)

    # Tokenizer (char-level): load or fit & save
    TOK_FILE = MODEL_DIR / "tokenizer_small.pkl"
    try:
        if TOK_FILE.exists():
            tokenizer = joblib.load(TOK_FILE)
        else:
            tokenizer = Tokenizer(char_level=True, oov_token='[OOV]')
            tokenizer.fit_on_texts(np.concatenate([Xtr_text, Xte_text]))
            joblib.dump(tokenizer, TOK_FILE)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Tokenizer error: {e}'})

    # sequences & padding
    try:
        Xtr = pad_sequences(tokenizer.texts_to_sequences(Xtr_text), maxlen=MAX_LEN, padding='post', truncating='post')
        Xte = pad_sequences(tokenizer.texts_to_sequences(Xte_text), maxlen=MAX_LEN, padding='post', truncating='post')
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Failed to create sequences: {e}'})

    # class weights (optional)
    try:
        classes = np.unique(y_train_enc)
        cw = dict(zip(classes, compute_class_weight('balanced', classes=classes, y=y_train_enc)))
    except Exception:
        cw = None

    # Build or load model
    MODEL_FILE = MODEL_DIR / "bilstm_small.h5"
    try:
        num_classes = len(le.classes_)
        if MODEL_FILE.exists():
            model = tf.keras.models.load_model(str(MODEL_FILE))
            model_loaded = True
            msg = "Loaded existing Bi-LSTM model."
        else:
            vocab_size = len(tokenizer.word_index) + 1
            if num_classes == 2:
                out_units = 1
                out_act = 'sigmoid'
                loss = 'binary_crossentropy'
            else:
                out_units = num_classes
                out_act = 'softmax'
                loss = 'sparse_categorical_crossentropy'

            model = Sequential([
                Embedding(input_dim=vocab_size, output_dim=EMBED, input_length=MAX_LEN),
                Bidirectional(LSTM(LSTM_UNITS)),
                Dropout(0.2),
                Dense(out_units, activation=out_act)
            ])
            model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])

            ck = ModelCheckpoint(str(MODEL_FILE), save_best_only=True, monitor='val_loss', verbose=0)
            es = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=0)

            # Train - careful: for larger datasets this will block the request. Prefer background task.
            try:
                model.fit(Xtr, y_train_enc, validation_split=0.1, epochs=EPOCHS, batch_size=BATCH,
                          callbacks=[ck, es], class_weight=cw, verbose=2)
                model_loaded = False
                msg = "Trained and saved new Bi-LSTM model."
            except Exception as e:
                return render(request, 'prediction.html', {'error': f'Training failed: {e}'})
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Model build/load error: {e}'})

    # Predict & evaluate same as your other views
    try:
        probs = model.predict(Xte, batch_size=1024)
        if num_classes == 2:
            preds = (probs.ravel() >= 0.5).astype(int)
        else:
            preds = np.argmax(probs, axis=1)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Prediction failed: {e}'})

    # Update metrics lists if calculateMetrics does not exist
    if 'calculateMetrics' in globals():
        calculateMetrics("BiLSTM_small", preds, y_test_enc)
    else:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        if 'accuracy' not in globals() or not isinstance(accuracy, list):
            accuracy = []
        if 'precision' not in globals() or not isinstance(precision, list):
            precision = []
        if 'recall' not in globals() or not isinstance(recall, list):
            recall = []
        if 'fscore' not in globals() or not isinstance(fscore, list):
            fscore = []
        acc = accuracy_score(y_test_enc, preds) * 100.0
        p, r, f, _ = precision_recall_fscore_support(y_test_enc, preds, average='weighted', zero_division=0)
        precision.append(p * 100.0); recall.append(r * 100.0); fscore.append(f * 100.0); accuracy.append(acc)

    # Save tokenizer & encoder (reinforce)
    joblib.dump(tokenizer, TOK_FILE)
    joblib.dump(le, LE_FILE)

    return render(request, 'prediction.html', {
        'algorithm': 'Bi-LSTM (compact)',
        'message': msg,
        'accuracy': f"{accuracy[-1]:.2f}%" if 'accuracy' in globals() and accuracy else None,
        'precision': f"{precision[-1]:.2f}%" if 'precision' in globals() and precision else None,
        'recall': f"{recall[-1]:.2f}%" if 'recall' in globals() and recall else None,
        'fscore': f"{fscore[-1]:.2f}%" if 'fscore' in globals() and fscore else None
    })


# paste this into application/views.py replacing your current train_bigru_view
import os
import joblib
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, GRU, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from django.shortcuts import render

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

def train_bigru_view(request):
    """
    Robust Bi-GRU training view that uses URL/text globals if available.
    Falls back to splitting df['url']/df['type'] if needed.
    """
    global accuracy, precision, recall, fscore

    # Prepare text inputs (prefer precomputed URL globals)
    try:
        if 'x_train_urls' in globals() and 'x_test_urls' in globals() and x_train_urls and x_test_urls:
            Xtr_text = np.array(x_train_urls).astype(str)
            Xte_text = np.array(x_test_urls).astype(str)
            ytr_raw = np.array(y_train_raw).astype(str)
            yte_raw = np.array(y_test_raw).astype(str)
        else:
            # fallback to df splitting
            if 'df' in globals() and 'url' in df.columns and 'type' in df.columns:
                from sklearn.model_selection import train_test_split
                X = df['url'].astype(str).values
                y = df['type'].astype(str).values
                Xtr_text, Xte_text, ytr_raw, yte_raw = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                Xtr_text = Xtr_text.astype(str)
                Xte_text = Xte_text.astype(str)
                ytr_raw = np.array(ytr_raw).astype(str)
                yte_raw = np.array(yte_raw).astype(str)
            else:
                return render(request, 'prediction.html', {'error': '❌ Please upload and split the dataset first.'})
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Error preparing data: {e}'})

    # Config (small)
    MAX_LEN = 150
    EMBED = 32
    GRU_UNITS = 64
    BATCH = 128
    EPOCHS = 5
    PATIENCE = 2

    # Label encoder: load or fit & save
    LE_FILE = MODEL_DIR / "labelenc_small.pkl"
    try:
        if LE_FILE.exists():
            le = joblib.load(LE_FILE)
        else:
            le = LabelEncoder().fit(ytr_raw)
            joblib.dump(le, LE_FILE)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Label encoder error: {e}'})

    y_train_enc = le.transform(ytr_raw)
    y_test_enc  = le.transform(yte_raw)

    # Tokenizer (char-level): load or fit & save
    TOK_FILE = MODEL_DIR / "tokenizer_small.pkl"
    try:
        if TOK_FILE.exists():
            tokenizer = joblib.load(TOK_FILE)
        else:
            tokenizer = Tokenizer(char_level=True, oov_token='[OOV]')
            tokenizer.fit_on_texts(np.concatenate([Xtr_text, Xte_text]))
            joblib.dump(tokenizer, TOK_FILE)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Tokenizer error: {e}'})

    # Sequences & padding
    try:
        Xtr = pad_sequences(tokenizer.texts_to_sequences(Xtr_text), maxlen=MAX_LEN, padding='post', truncating='post')
        Xte = pad_sequences(tokenizer.texts_to_sequences(Xte_text), maxlen=MAX_LEN, padding='post', truncating='post')
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Sequence creation failed: {e}'})

    # Class weights (optional)
    try:
        classes = np.unique(y_train_enc)
        cw = dict(zip(classes, compute_class_weight('balanced', classes=classes, y=y_train_enc)))
    except Exception:
        cw = None

    # Build or load model
    MODEL_FILE = MODEL_DIR / "bigru_small.h5"
    try:
        num_classes = len(le.classes_)
        if MODEL_FILE.exists():
            model = tf.keras.models.load_model(str(MODEL_FILE))
            msg = "Loaded existing Bi-GRU model."
        else:
            vocab_size = len(tokenizer.word_index) + 1
            model = Sequential([
                Embedding(input_dim=vocab_size, output_dim=EMBED, input_length=MAX_LEN),
                Bidirectional(GRU(GRU_UNITS)),
                Dropout(0.2),
                Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
            ])
            loss = 'sparse_categorical_crossentropy'
            model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
            ck = ModelCheckpoint(str(MODEL_FILE), save_best_only=True, monitor='val_loss', verbose=0)
            es = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True, verbose=0)

            # Train (synchronous; reduce EPOCHS for quick test)
            try:
                model.fit(Xtr, y_train_enc, validation_split=0.1, epochs=EPOCHS,
                          batch_size=BATCH, callbacks=[ck, es], class_weight=cw, verbose=2)
                msg = "Trained and saved new Bi-GRU model."
            except Exception as e:
                return render(request, 'prediction.html', {'error': f'Training failed: {e}'})
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Model build/load error: {e}'})

    # Predict & Evaluate
    try:
        probs = model.predict(Xte, batch_size=1024)
        if probs.ndim == 1 or (probs.ndim == 2 and probs.shape[1] == 1):
            preds = (probs.ravel() > 0.5).astype(int)
        else:
            preds = np.argmax(probs, axis=1)
    except Exception as e:
        return render(request, 'prediction.html', {'error': f'Prediction failed: {e}'})

    # Metrics (append to global lists if calculateMetrics not present)
    if 'calculateMetrics' in globals():
        calculateMetrics("BiGRU_small", preds, y_test_enc)
    else:
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        if 'accuracy' not in globals() or not isinstance(accuracy, list):
            accuracy = []
        if 'precision' not in globals() or not isinstance(precision, list):
            precision = []
        if 'recall' not in globals() or not isinstance(recall, list):
            recall = []
        if 'fscore' not in globals() or not isinstance(fscore, list):
            fscore = []

        acc = accuracy_score(y_test_enc, preds) * 100.0
        p, r, f, _ = precision_recall_fscore_support(y_test_enc, preds, average='weighted', zero_division=0)
        precision.append(p * 100.0); recall.append(r * 100.0); fscore.append(f * 100.0); accuracy.append(acc)

    # Save tokenizer & encoder
    joblib.dump(tokenizer, TOK_FILE)
    joblib.dump(le, LE_FILE)

    return render(request, 'prediction.html', {
        'algorithm': 'Bi-GRU (compact)',
        'message': msg,
        'accuracy': f"{accuracy[-1]:.2f}%" if 'accuracy' in globals() and accuracy else None,
        'precision': f"{precision[-1]:.2f}%" if 'precision' in globals() and precision else None,
        'recall': f"{recall[-1]:.2f}%" if 'recall' in globals() and recall else None,
        'fscore': f"{fscore[-1]:.2f}%" if 'fscore' in globals() and fscore else None
    })


accuracy = []
precision = []
recall = []
fscore = []

def performance_summary_view(request):
    global accuracy, precision, recall, fscore

    algorithm_names = ["Bi-lstm","Bi-GRU"]

    # Ensure all models have been evaluated
    if len(accuracy) < len(algorithm_names):
        return render(request, 'prediction.html', {
            'error': '❌ Not all models have been evaluated yet.'
        })

    # Create table
    columns = ["Algorithm Name", "Precision", "Recall", "F1 Score", "Accuracy"]
    values = []
    for i in range(len(algorithm_names)):
        values.append([
            algorithm_names[i],
            round(precision[i], 2),
            round(recall[i], 2),
            round(fscore[i], 2),
            round(accuracy[i], 2)
        ])

    temp = pd.DataFrame(values, columns=columns)

    # Save plots in static/images
    static_images_dir = os.path.join('static', 'images')
    os.makedirs(static_images_dir, exist_ok=True)

    chart_path = os.path.join(static_images_dir, 'performance_chart.png')
    pie_path = os.path.join(static_images_dir, 'accuracy_pie.png')

    # --- 📊 Bar charts (Precision, Recall, F1, Accuracy) ---
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle("Performance Metrics of Different Models", fontsize=16, color="black")

    axs[0, 0].bar(temp["Algorithm Name"], temp["Precision"], color='skyblue')
    axs[0, 0].set_title("Precision", color="black")
    axs[0, 0].tick_params(axis='x', rotation=15)

    axs[0, 1].bar(temp["Algorithm Name"], temp["Recall"], color='orange')
    axs[0, 1].set_title("Recall", color="black")
    axs[0, 1].tick_params(axis='x', rotation=15)

    axs[1, 0].bar(temp["Algorithm Name"], temp["F1 Score"], color='green')
    axs[1, 0].set_title("F1 Score", color="black")
    axs[1, 0].tick_params(axis='x', rotation=15)

    axs[1, 1].bar(temp["Algorithm Name"], temp["Accuracy"], color='purple')
    axs[1, 1].set_title("Accuracy", color="black")
    axs[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(chart_path)
    plt.close()

    # --- 📊 Pie chart for Accuracy comparison ---
    plt.figure(figsize=(6,6))
    plt.pie(
        temp["Accuracy"], 
        labels=temp["Algorithm Name"], 
        autopct='%1.1f%%', 
        startangle=140
    )
    plt.title("Accuracy Distribution Across Models", fontsize=14, color="black")
    plt.savefig(pie_path)
    plt.close()

    return render(request, 'prediction.html', {
        'table': temp.to_html(classes='table table-bordered table-hover', index=False),
        'chart_url': '/static/images/performance_chart.png',
        'pie_url': '/static/images/accuracy_pie.png'
    })

# application/views.py
from django.shortcuts import render
from django.core.files.storage import default_storage
import pandas as pd
import numpy as np
import os
import joblib
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# prediction settings (must match training)
MODEL_DIR = Path("model")
MODEL_FILE = MODEL_DIR / "bigru_small.h5"
TOK_FILE   = MODEL_DIR / "tokenizer_small.pkl"
LE_FILE    = MODEL_DIR / "labelenc_small.pkl"
MAX_LEN = 150
PRED_BATCH = 1024

def _find_url_column(df: pd.DataFrame):
    """Return the most-likely URL/text column. Prefer 'url' if present."""
    if 'url' in df.columns:
        return 'url'
    for c in df.columns:
        if 'url' in c.lower():
            return c
    obj_cols = df.select_dtypes(include=['object']).columns
    for c in obj_cols:
        sample = df[c].dropna().astype(str).head(20).tolist()
        if any(('.' in s) or ('http' in s.lower()) for s in sample):
            return c
    return obj_cols[0] if len(obj_cols) > 0 else None

def predict_view(request):
    """
    Accepts either:
      - single URL via POST form field 'url_text'
      - or a CSV file via file input 'test_file' (or 'file')
    Returns:
      - for single URL: context keys 'single_predict', 'single_label', 'single_conf'
      - for file: 'predict' containing an HTML table (first 100 rows)
    """
    # quick check models exist (we'll load later)
    if not MODEL_FILE.exists() or not TOK_FILE.exists():
        return render(request, "prediction.html", {"error": "❌ Trained Bi-GRU model or tokenizer not found. Please train the model first."})

    # ---------- Case A: single URL text (preferred UI) ----------
    url_text = request.POST.get('url_text')
    if request.method == 'POST' and url_text:
        url = str(url_text).strip().lower()
        if url == "":
            return render(request, "prediction.html", {"error": "❌ Please enter a URL to predict."})

        # Load tokenizer, label encoder, model
        try:
            tokenizer = joblib.load(str(TOK_FILE))
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Failed to load tokenizer: {e}"})
        try:
            model = tf.keras.models.load_model(str(MODEL_FILE))
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Failed to load model: {e}"})
        le = None
        if LE_FILE.exists():
            try:
                le = joblib.load(str(LE_FILE))
            except Exception:
                le = None

        # Prepare input
        seq = tokenizer.texts_to_sequences([url])
        X = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')

        # Predict
        try:
            probs = model.predict(X, batch_size=1)
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Prediction failed: {e}"})

        # Extract prediction & confidence robustly
        if probs.ndim == 1 or (probs.ndim == 2 and probs.shape[1] == 1):
            # binary
            score = float(probs.ravel()[0])
            pred = int(score >= 0.5)
            confidence = round(score, 4)
        else:
            probs_arr = probs.ravel()
            pred = int(np.argmax(probs_arr))
            confidence = round(float(np.max(probs_arr)), 4)

        # Map numeric class to label using label encoder if present else fallback mapping
        label = None
        if le is not None:
            try:
                label = str(le.inverse_transform([pred])[0])
            except Exception:
                label = None
        if label is None:
            fallback = {0: 'benign', 1: 'defacement', 2: 'malware', 3: 'phishing'}
            label = fallback.get(pred, "unknown")

        # Return single prediction context
        return render(request, "prediction.html", {
            "single_predict": url,
            "single_label": label,
            "single_conf": f"{confidence:.4f}"
        })

    # ---------- Case B: CSV file uploaded for batch prediction ----------
    # Accept either 'test_file' (template uses that) or legacy 'file'
    upload_file = None
    if request.method == 'POST' and (request.FILES.get('test_file') or request.FILES.get('file')):
        upload_file = request.FILES.get('test_file') or request.FILES.get('file')

    if upload_file:
        # Save & read uploaded file temporarily and then delete
        tmp_name = default_storage.save(upload_file.name, upload_file)
        tmp_path = default_storage.path(tmp_name)
        try:
            df = pd.read_csv(tmp_path, low_memory=False)
        except Exception as e:
            default_storage.delete(tmp_name)
            return render(request, "prediction.html", {"error": f"❌ Failed to read CSV: {e}"})
        default_storage.delete(tmp_name)

        # Clean column names & detect url column
        df.columns = df.columns.str.strip()
        if 'compromised' in df.columns:
            df = df.drop(columns=['compromised'])
        url_col = _find_url_column(df)
        if url_col is None:
            return render(request, "prediction.html", {"error": "❌ No text/url column found in uploaded file."})

        # Clean rows
        df[url_col] = df[url_col].astype(str).str.strip().str.lower()
        df = df[~df[url_col].isin(['', 'nan', 'none'])]
        df = df.dropna(subset=[url_col])
        df = df.drop_duplicates(subset=[url_col])
        if df.shape[0] == 0:
            return render(request, "prediction.html", {"error": "❌ No valid URL rows found after cleaning."})

        # Load artifacts
        try:
            tokenizer = joblib.load(str(TOK_FILE))
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Failed to load tokenizer: {e}"})
        le = None
        if LE_FILE.exists():
            try:
                le = joblib.load(str(LE_FILE))
            except Exception:
                le = None
        try:
            model = tf.keras.models.load_model(str(MODEL_FILE))
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Failed to load model: {e}"})

        # Prepare & predict
        urls = df[url_col].astype(str).values
        seqs = tokenizer.texts_to_sequences(urls)
        X = pad_sequences(seqs, maxlen=MAX_LEN, padding='post', truncating='post')

        try:
            probs = model.predict(X, batch_size=PRED_BATCH)
        except Exception as e:
            return render(request, "prediction.html", {"error": f"❌ Prediction failed: {e}"})

        # Convert probs to preds & confidences
        if probs.ndim == 1:
            preds = (probs > 0.5).astype(int)
            prob_primary = probs.tolist()
        elif probs.shape[1] == 1:
            preds = (probs.ravel() > 0.5).astype(int)
            prob_primary = probs.ravel().tolist()
        else:
            preds = np.argmax(probs, axis=1)
            prob_primary = np.max(probs, axis=1).tolist()

        # Map labels
        if le is not None:
            try:
                labels = le.inverse_transform(preds)
                labels = [str(l) for l in labels]
            except Exception:
                le = None
        if le is None:
            mapping = {0: 'benign', 1: 'defacement', 2: 'malware', 3: 'phishing'}
            labels = [mapping.get(int(p), "unknown") for p in preds]

        df = df.copy()
        df['prediction'] = preds
        df['predicted_label'] = labels
        df['confidence'] = np.round(prob_primary, 4)

        return render(request, "prediction.html", {
            "predict": df.head(100).to_html(classes="table table-bordered", index=False)
        })

    # ---------- Default GET -> render upload / single-url UI ----------
    return render(request, "prediction.html", {"test": True})
