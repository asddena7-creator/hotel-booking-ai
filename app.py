import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# =========================================================
# إعدادات الصفحة
# =========================================================
st.set_page_config(
    page_title="Hotel Booking AI",
    page_icon="🏨",
    layout="wide"
)

# =========================================================
# تنسيق عربي من اليمين إلى اليسار
# ملاحظة: عناوين الرسوم البيانية باللغة الإنجليزية حتى لا
# تظهر الحروف العربية معكوسة داخل Plotly.
# =========================================================
st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        direction: rtl;
        text-align: right;
        font-family: Arial, Tahoma, sans-serif;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"] {
        direction: rtl;
    }
    .block-container {
        direction: rtl;
        text-align: right;
        padding-top: 1.7rem;
    }
    h1, h2, h3, h4, p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        direction: rtl;
        text-align: right;
    }
    div[data-testid="stMetric"] {
        direction: rtl;
        text-align: right;
    }
    div[data-testid="stDataFrame"] {
        direction: rtl;
    }
    button, input, textarea {
        font-family: Arial, Tahoma, sans-serif;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("نظام التنبؤ بإلغاء حجوزات الفنادق")
st.write(
    "مشروع ذكاء اصطناعي يقدّر احتمالية إلغاء الحجز اعتماداً على معلومات الحجز."
)

MODEL_PATH = "hotel_booking_cancellation_model.pkl"
DATA_PATH = "hotel_bookings.csv"

# =========================================================
# تحميل النموذج والبيانات
# =========================================================
@st.cache_resource
def load_model_bundle():
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_columns" not in bundle:
        raise ValueError("ملف النموذج لا يحتوي على البيانات المطلوبة.")
    return bundle

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not os.path.isfile(MODEL_PATH):
    st.error(
        "ملف النموذج غير موجود. تأكدي من رفع "
        "hotel_booking_cancellation_model.pkl بجانب ملف app.py في GitHub."
    )
    st.stop()

if not os.path.isfile(DATA_PATH):
    st.error(
        "ملف البيانات غير موجود. تأكدي من رفع "
        "hotel_bookings.csv بجانب ملف app.py في GitHub."
    )
    st.stop()

try:
    bundle = load_model_bundle()
    MODEL = bundle["model"]
    FEATURE_COLUMNS = list(bundle["feature_columns"])
    THRESHOLD = float(bundle.get("threshold", 0.4))
    df = load_data()
except Exception as error:
    st.error(f"تعذّر تحميل ملفات المشروع: {error}")
    st.stop()

# =========================================================
# الحقول المستخدمة في النموذج
# =========================================================
numeric_fields = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

categorical_fields = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "agent",
    "customer_type",
]

all_fields = categorical_fields + numeric_fields

arabic_labels = {
    "hotel": "نوع الفندق",
    "lead_time": "عدد الأيام بين الحجز والوصول",
    "arrival_date_year": "سنة الوصول",
    "arrival_date_month": "شهر الوصول",
    "arrival_date_week_number": "رقم أسبوع الوصول",
    "arrival_date_day_of_month": "يوم الوصول",
    "stays_in_weekend_nights": "عدد ليالي نهاية الأسبوع",
    "stays_in_week_nights": "عدد ليالي أيام الأسبوع",
    "adults": "عدد البالغين",
    "children": "عدد الأطفال",
    "babies": "عدد الرضّع",
    "meal": "نوع الوجبة",
    "country": "بلد العميل",
    "market_segment": "قطاع السوق",
    "distribution_channel": "قناة الحجز",
    "is_repeated_guest": "هل العميل متكرر؟",
    "previous_cancellations": "عدد الإلغاءات السابقة",
    "previous_bookings_not_canceled": "الحجوزات السابقة غير الملغاة",
    "reserved_room_type": "نوع الغرفة المحجوزة",
    "assigned_room_type": "نوع الغرفة المخصصة",
    "booking_changes": "عدد تعديلات الحجز",
    "deposit_type": "نوع التأمين",
    "agent": "رقم الوكيل",
    "customer_type": "نوع العميل",
    "days_in_waiting_list": "عدد أيام الانتظار",
    "adr": "متوسط السعر اليومي",
    "required_car_parking_spaces": "عدد مواقف السيارات المطلوبة",
    "total_of_special_requests": "عدد الطلبات الخاصة",
}

required_columns = all_fields + ["is_canceled"]
missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    st.error("أعمدة غير موجودة في ملف البيانات: " + "، ".join(missing_columns))
    st.stop()

def get_options(column):
    values = df[column].dropna().unique().tolist()
    return sorted(values, key=lambda value: str(value).lower())

def get_default(column):
    if column in categorical_fields:
        modes = df[column].mode(dropna=True)
        options = get_options(column)
        if len(modes) > 0:
            return modes.iloc[0]
        return options[0] if options else ""
    median_value = pd.to_numeric(df[column], errors="coerce").median()
    return 0.0 if pd.isna(median_value) else float(median_value)

defaults = {column: get_default(column) for column in all_fields}

# =========================================================
# معلومات جانبية
# =========================================================
with st.sidebar:
    st.header("معلومات المشروع")
    st.write("اسم النموذج: Random Forest Classifier")
    st.write(f"عدد خصائص النموذج: {len(FEATURE_COLUMNS)}")
    st.write(f"عتبة التنبؤ: {THRESHOLD}")
    st.caption("يتم استخدام النموذج المحفوظ دون إعادة تدريبه عند فتح الموقع.")

# =========================================================
# مؤشرات عامة
# =========================================================
total_bookings = len(df)
cancellation_rate = float(pd.to_numeric(df["is_canceled"], errors="coerce").mean() * 100)
hotel_types_count = int(df["hotel"].nunique())

metric1, metric2, metric3 = st.columns(3)
metric1.metric("إجمالي الحجوزات", f"{total_bookings:,}")
metric2.metric("نسبة الإلغاء في البيانات", f"{cancellation_rate:.1f}%")
metric3.metric("أنواع الفنادق", str(hotel_types_count))

st.divider()

tab_overview, tab_predict, tab_importance, tab_history = st.tabs(
    ["نظرة عامة وتحليل البيانات", "التنبؤ بإلغاء حجز", "أهمية الخصائص", "سجل التنبؤات"]
)

# حفظ سجل التنبؤات خلال جلسة الموقع
if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

# =========================================================
# التبويب الأول: الرسوم البيانية
# =========================================================
with tab_overview:
    st.subheader("تحليل بيانات الحجوزات")
    st.write(
        "تعرض المخططات توزيع الحجوزات في البيانات الأصلية، "
        "وتساعد على ملاحظة الاختلافات بين أنواع الفنادق وحالات الإلغاء."
    )

    left_chart, right_chart = st.columns(2)

    with left_chart:
        hotel_counts = (
            df["hotel"].value_counts()
            .rename_axis("Hotel type")
            .reset_index(name="Bookings")
        )
        fig_hotels = px.bar(
            hotel_counts,
            x="Hotel type",
            y="Bookings",
            title="Number of Bookings by Hotel Type",
            text="Bookings",
            labels={
                "Hotel type": "Hotel type",
                "Bookings": "Number of bookings"
            },
        )
        fig_hotels.update_layout(height=420, margin=dict(l=25, r=25, t=75, b=45))
        st.plotly_chart(fig_hotels, use_container_width=True)

    with right_chart:
        cancellation_by_hotel = (
            df.groupby("hotel", dropna=False)["is_canceled"]
            .mean()
            .mul(100)
            .reset_index(name="Cancellation Rate")
        )
        fig_hotel_cancel = px.bar(
            cancellation_by_hotel,
            x="hotel",
            y="Cancellation Rate",
            title="Cancellation Rate by Hotel Type",
            text=cancellation_by_hotel["Cancellation Rate"].map(lambda value: f"{value:.1f}%"),
            labels={
                "hotel": "Hotel type",
                "Cancellation Rate": "Cancellation rate (%)"
            },
        )
        fig_hotel_cancel.update_layout(
            height=420,
            yaxis_range=[0, 100],
            margin=dict(l=25, r=25, t=75, b=45),
        )
        st.plotly_chart(fig_hotel_cancel, use_container_width=True)

    st.subheader("توزيع الحجوزات حسب حالة الإلغاء")
    cancellation_counts = df["is_canceled"].value_counts().reindex([0, 1], fill_value=0)
    status_df = pd.DataFrame({
        "Booking status": ["Not canceled", "Canceled"],
        "Number of bookings": [
            int(cancellation_counts.loc[0]),
            int(cancellation_counts.loc[1]),
        ],
    })
    fig_status = px.pie(
        status_df,
        names="Booking status",
        values="Number of bookings",
        title="Booking Cancellation Distribution",
        hole=0.35,
    )
    fig_status.update_layout(height=430, margin=dict(l=25, r=25, t=75, b=35))
    st.plotly_chart(fig_status, use_container_width=True)

    st.caption(
        "ملاحظة: المخططات في هذا القسم تصف بيانات الحجوزات الأصلية، "
        "ولا تمثل تنبؤات لحجوزات جديدة."
    )

# =========================================================
# التبويب الثاني: التنبؤ
# =========================================================
with tab_predict:
    st.subheader("إدخال بيانات الحجز")
    st.write("اختاري المعلومات المناسبة، ثم اضغطي زر التنبؤ.")

    entered_values = {}

    with st.form("hotel_prediction_form"):
        st.markdown("#### معلومات الفندق وتاريخ الوصول")
        cols = st.columns(2)

        first_fields = [
            "hotel",
            "arrival_date_year",
            "arrival_date_month",
            "arrival_date_week_number",
            "arrival_date_day_of_month",
            "lead_time",
        ]

        for index, field in enumerate(first_fields):
            with cols[index % 2]:
                if field in categorical_fields:
                    options = get_options(field)
                    default_value = defaults[field]
                    default_index = options.index(default_value) if default_value in options else 0
                    entered_values[field] = st.selectbox(
                        arabic_labels[field],
                        options,
                        index=default_index,
                        key=f"prediction_{field}",
                    )
                else:
                    entered_values[field] = st.number_input(
                        arabic_labels[field],
                        min_value=0.0,
                        value=float(defaults[field]),
                        step=1.0,
                        key=f"prediction_{field}",
                    )

        st.markdown("#### تفاصيل الإقامة والضيوف")
        cols = st.columns(2)
        guest_fields = [
            "stays_in_weekend_nights",
            "stays_in_week_nights",
            "adults",
            "children",
            "babies",
            "meal",
        ]

        for index, field in enumerate(guest_fields):
            with cols[index % 2]:
                if field in categorical_fields:
                    options = get_options(field)
                    default_value = defaults[field]
                    default_index = options.index(default_value) if default_value in options else 0
                    entered_values[field] = st.selectbox(
                        arabic_labels[field],
                        options,
                        index=default_index,
                        key=f"prediction_{field}",
                    )
                else:
                    entered_values[field] = st.number_input(
                        arabic_labels[field],
                        min_value=0.0,
                        value=float(defaults[field]),
                        step=1.0,
                        key=f"prediction_{field}",
                    )

        st.markdown("#### معلومات العميل والحجز")
        remaining_fields = [field for field in all_fields if field not in entered_values]
        cols = st.columns(2)

        for index, field in enumerate(remaining_fields):
            with cols[index % 2]:
                if field in categorical_fields:
                    options = get_options(field)
                    default_value = defaults[field]
                    default_index = options.index(default_value) if default_value in options else 0
                    entered_values[field] = st.selectbox(
                        arabic_labels[field],
                        options,
                        index=default_index,
                        key=f"prediction_{field}",
                    )
                else:
                    step_value = 0.1 if field == "adr" else 1.0
                    entered_values[field] = st.number_input(
                        arabic_labels[field],
                        min_value=0.0,
                        value=float(defaults[field]),
                        step=step_value,
                        key=f"prediction_{field}",
                    )

        submitted = st.form_submit_button(
            "تحليل الحجز والتنبؤ",
            use_container_width=True
        )

    if submitted:
        try:
            input_df = pd.DataFrame(
                [{field: entered_values[field] for field in all_fields}]
            )

            # المحافظة على طريقة الترميز المستخدمة في النموذج المحفوظ
            for column in categorical_fields:
                input_df[column] = input_df[column].astype(str)

            encoded_df = pd.get_dummies(
                input_df,
                columns=categorical_fields,
                drop_first=True,
            )
            encoded_df = encoded_df.reindex(
                columns=FEATURE_COLUMNS,
                fill_value=0,
            )

            probability = float(MODEL.predict_proba(encoded_df)[0][1])
            prediction = int(probability >= THRESHOLD)

            if prediction == 1:
                result = "مرجّح إلغاء الحجز"
                st.warning(f"نتيجة النموذج: **{result}**")
            else:
                result = "مرجّح عدم إلغاء الحجز"
                st.success(f"نتيجة النموذج: **{result}**")

            st.metric("احتمالية إلغاء الحجز", f"{probability * 100:.2f}%")
            st.progress(float(np.clip(probability, 0, 1)))

            st.info(
                f"عتبة القرار المستخدمة هي {THRESHOLD:.2f}. "
                "إذا كانت احتمالية الإلغاء مساوية للعتبة أو أعلى منها، "
                "يصنّف النموذج الحجز على أنه مرجّح الإلغاء."
            )

            history_item = {
                "التاريخ": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "النتيجة": result,
                "احتمالية الإلغاء": f"{probability * 100:.2f}%",
                "عتبة القرار": f"{THRESHOLD:.2f}",
            }
            st.session_state["prediction_history"].insert(0, history_item)

        except Exception as error:
            st.error(
                "حدث خطأ أثناء تنفيذ التنبؤ. "
                "قد يكون هناك اختلاف بين تجهيز بيانات الإدخال وطريقة تدريب النموذج."
            )
            st.code(str(error))

# =========================================================
# التبويب الثالث: أهمية الخصائص
# =========================================================
with tab_importance:
    st.subheader("أهمية الخصائص في النموذج")
    st.write(
        "يوضح المخطط أكثر عشر خصائص اعتمد عليها نموذج Random Forest. "
        "كلما زادت قيمة الأهمية، زادت مساهمة الخاصية في قرارات النموذج."
    )

    if hasattr(MODEL, "feature_importances_"):
        importances = np.asarray(MODEL.feature_importances_, dtype=float)

        if len(importances) == len(FEATURE_COLUMNS):
            importance_df = pd.DataFrame({
                "Feature": FEATURE_COLUMNS,
                "Importance": importances,
            })

            importance_df = (
                importance_df.sort_values("Importance", ascending=False)
                .head(10)
                .sort_values("Importance", ascending=True)
            )

            fig_importance = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 10 Most Important Features",
                text=importance_df["Importance"].map(lambda value: f"{value:.3f}"),
                labels={
                    "Feature": "Feature",
                    "Importance": "Importance score",
                },
            )
            fig_importance.update_traces(
                textposition="outside",
                cliponaxis=False,
            )
            fig_importance.update_layout(
                height=620,
                margin=dict(l=40, r=75, t=80, b=55),
                xaxis_title="Importance score",
                yaxis_title="Feature",
            )
            st.plotly_chart(fig_importance, use_container_width=True)

            st.markdown("#### تفسير المخطط")
            st.write(
                "يعرض المخطط الخصائص العشر الأعلى أهمية في النموذج، مرتبة من الأقل إلى الأعلى. "
                "تساعد هذه النتائج على فهم المعلومات التي يعتمد عليها النموذج بدرجة أكبر. "
                "لكن أهمية الخاصية لا تثبت أنها سبب مباشر لإلغاء الحجز."
            )
        else:
            st.warning(
                "تعذّر رسم المخطط لأن عدد قيم أهمية الخصائص لا يطابق عدد أسماء الخصائص في النموذج."
            )
    else:
        st.info("النموذج الحالي لا يحتوي على خاصية جاهزة لحساب أهمية الخصائص.")

# =========================================================
# التبويب الرابع: سجل التنبؤات
# =========================================================
with tab_history:
    st.subheader("سجل التنبؤات")

    history = st.session_state.get("prediction_history", [])

    if len(history) == 0:
        st.info(
            "لا توجد تنبؤات مسجلة حتى الآن. "
            "انتقلي إلى تبويب «التنبؤ بإلغاء حجز» ونفّذي تنبؤاً، "
            "ثم ارجعي إلى هذا التبويب لعرضه."
        )
    else:
        history_df = pd.DataFrame(history)
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="تنزيل سجل التنبؤات",
            data=csv_data,
            file_name="hotel_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if st.button("مسح سجل التنبؤات"):
            st.session_state["prediction_history"] = []
            st.rerun()

# =========================================================
# تذييل الموقع
# =========================================================
st.divider()
st.caption(
    "هذا المشروع نظام تجريبي تعليمي. التنبؤ تقدير صادر عن نموذج ذكاء اصطناعي "
    "ولا يمثل قراراً مؤكداً بشأن الحجز."
)
