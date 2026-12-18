# ============================================================
# CONFIGURATION
# ============================================================
CASE_ID = "c.mac"
CASE_TITLE = "Machine Condition State"

MODEL_NAME = "knn"
FEATURES = ["vib_rms_mms", "bearing_temp_c", "accel_peak_g", "spindle_krpm"]
CLASS_LABELS = ["healthy", "degrading", "fault"]

# ============================================================
# UTILITY
# ============================================================
def label_of(class_id):
    return CLASS_LABELS[int(class_id)]

def class_ids():
    return list(range(len(CLASS_LABELS)))

def prob_columns():
    return ["y_pred_prob_" + label for label in CLASS_LABELS]

def feature_columns():
    return ["timestamp"] + FEATURES

def truth_columns():
    return ["timestamp"] + FEATURES + ["y", "y_label"]

def prediction_columns():
    return ["timestamp"] + FEATURES + ["y_pred", "y_label_pred"] + prob_columns()
