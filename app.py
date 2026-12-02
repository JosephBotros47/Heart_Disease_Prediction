"""CardioInsight | bilingual academic heart-disease classifier.
Run: streamlit run streamlit_app.py
Place the original heart_disease_model.joblib beside this file.
Backend smoke test: python streamlit_app.py --self-test
"""
from pathlib import Path
import json
import math
import sys
import warnings
import joblib
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

MODEL_PATH = Path(__file__).resolve().with_name('heart_disease_model.joblib')
FEATURES = ['BMI','Smoking','AlcoholDrinking','Stroke','PhysicalHealth','MentalHealth','DiffWalking','Sex','AgeCategory','Race','Diabetic','PhysicalActivity','GenHealth','SleepTime','Asthma','KidneyDisease','SkinCancer']
YESNO = ['No','Yes']
AGES = ['18-24','25-29','30-34','35-39','40-44','45-49','50-54','55-59','60-64','65-69','70-74','75-79','80 or older']
RACES = ['American Indian/Alaskan Native','Asian','Black','Hispanic','Other','White']
DIABETES = ['No','No, borderline diabetes','Yes','Yes (during pregnancy)']
HEALTH = ['Poor','Fair','Good','Very good','Excellent']
# Each entry contains English/Arabic labels, allowed choices or numeric limits, and help text.
FIELDS = {
 'AgeCategory': ('Age group','الفئة العمرية',AGES,'',''),
 'Sex': ('Sex (original survey categories)','الجنس (فئات الاستبيان الأصلية)',['Female','Male'],'',''),
 'BMI': ('Body mass index (BMI)','مؤشر كتلة الجسم (BMI)',(12.02,94.85,0.01),'Weight (kg) ÷ height (m)².','الوزن بالكيلوجرام ÷ مربع الطول بالمتر.'),
 'Race': ('Race / ethnicity','الفئة العرقية',RACES,'Required by the original survey model. Select Other only if applicable.','متغير مطلوب في الموديل الأصلي. اختر أخرى فقط إذا كانت مناسبة.'),
 'GenHealth': ('How would you rate your general health?','كيف تقيّم حالتك الصحية العامة؟',HEALTH,'',''),
 'Smoking': ('Smoked 100 or more cigarettes in your lifetime?','هل دخنت 100 سيجارة على الأقل طوال حياتك؟',YESNO,'',''),
 'PhysicalActivity': ('Physical activity outside work in the last 30 days?','هل مارست نشاطًا بدنيًا خارج العمل خلال آخر 30 يومًا؟',YESNO,'',''),
 'AlcoholDrinking': ('Heavy alcohol consumption?','هل تتناول الكحول بكميات مرتفعة؟',YESNO,'Survey definition: over 14 drinks/week for men or 7 for women.','تعريف الاستبيان: أكثر من 14 مشروبًا أسبوعيًا للرجال أو 7 للنساء.'),
 'SleepTime': ('Hours of sleep per 24 hours','عدد ساعات النوم خلال 24 ساعة',(1,24,1),'',''),
 'PhysicalHealth': ('Days of poor physical health in the last 30 days','أيام سوء الصحة الجسدية خلال آخر 30 يومًا',(0,30,1),'',''),
 'MentalHealth': ('Days of poor mental health in the last 30 days','أيام سوء الصحة النفسية خلال آخر 30 يومًا',(0,30,1),'',''),
 'Diabetic': ('Have you been told you have diabetes?','هل سبق تشخيصك بمرض السكري؟',DIABETES,'',''),
 'Stroke': ('History of stroke?','هل سبق تشخيصك بسكتة دماغية؟',YESNO,'',''),
 'Asthma': ('History of asthma?','هل سبق تشخيصك بالربو؟',YESNO,'',''),
 'KidneyDisease': ('History of kidney disease?','هل سبق تشخيصك بمرض الكلى؟',YESNO,'',''),
 'SkinCancer': ('History of skin cancer?','هل سبق تشخيصك بسرطان الجلد؟',YESNO,'',''),
 'DiffWalking': ('Serious difficulty walking or climbing stairs?','هل تعاني صعوبة شديدة في المشي أو صعود السلالم؟',YESNO,'',''),
}
AR = {'Yes':'نعم','No':'لا','Female':'أنثى','Male':'ذكر','80 or older':'80 سنة فأكثر','American Indian/Alaskan Native':'السكان الأصليون لأمريكا / ألاسكا','Asian':'آسيوي','Black':'أسود','Hispanic':'هسباني / لاتيني','Other':'أخرى','White':'أبيض','No, borderline diabetes':'لا، مرحلة ما قبل السكري','Yes (during pregnancy)':'نعم، أثناء الحمل','Poor':'ضعيفة','Fair':'مقبولة','Good':'جيدة','Very good':'جيدة جدًا','Excellent':'ممتازة'}
SECTIONS = [
 ('01','Personal profile','البيانات الشخصية','Basic information and general health','البيانات الأساسية والحالة الصحية العامة',['AgeCategory','Sex','BMI','Race','GenHealth']),
 ('02','Lifestyle & wellbeing','نمط الحياة والصحة','Habits and recent wellbeing','العادات اليومية والصحة خلال الشهر الأخير',['Smoking','PhysicalActivity','AlcoholDrinking','SleepTime','PhysicalHealth','MentalHealth']),
 ('03','Medical history','التاريخ المرضي','Previous diagnoses and mobility','الأمراض السابقة والقدرة على الحركة',['Diabetic','Stroke','Asthma','KidneyDisease','SkinCancer','DiffWalking']),
]
DEMO = {'BMI':25.0,'Smoking':'No','AlcoholDrinking':'No','Stroke':'No','PhysicalHealth':0,'MentalHealth':0,'DiffWalking':'No','Sex':'Female','AgeCategory':'35-39','Race':'White','Diabetic':'No','PhysicalActivity':'Yes','GenHealth':'Good','SleepTime':7,'Asthma':'No','KidneyDisease':'No','SkinCancer':'No'}

def load_bundle():
    # Load only your own trusted local model, not a user-uploaded pickle.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', InconsistentVersionWarning)
        bundle = joblib.load(MODEL_PATH)
    if list(bundle['features']) != FEATURES or list(bundle['pipeline'].classes_) != [0,1]:
        raise ValueError('Unexpected model feature schema or classes.')
    if not 0 < float(bundle['threshold']) < 1:
        raise ValueError('Invalid decision threshold.')
    versions = {getattr(w.message,'original_sklearn_version','unknown') for w in caught if isinstance(w.message,InconsistentVersionWarning)}
    return bundle, sorted(versions)

def prepare_input(answers):
    out = {}
    for key in FEATURES:
        val = answers.get(key)
        spec = FIELDS[key][2]
        if val is None or val == '':
            raise ValueError(key)
        if isinstance(spec,list):
            if val not in spec:
                raise ValueError(key)
            if spec is YESNO: val = int(val == 'Yes')
            elif key == 'Sex': val = int(val == 'Male')
        else:
            val = float(val)
            if not math.isfinite(val) or not spec[0] <= val <= spec[1]:
                raise ValueError(key)
            if spec[2] == 1 and not val.is_integer():
                raise ValueError(key)
        out[key] = val
    return pd.DataFrame([out], columns=FEATURES)

def predict(bundle, answers):
    frame = prepare_input(answers)
    score = float(bundle['pipeline'].predict_proba(frame)[0, list(bundle['pipeline'].classes_).index(1)])
    threshold = float(bundle['threshold'])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Invalid model score')
    return {'score':score,'threshold':threshold,'class':int(score >= threshold)}

CSS = '''<style>
:root {color-scheme:light;}
.stApp {background:linear-gradient(155deg,#eef6f5 0%,#f7f9fc 48%,#edf3f8 100%); color:#142d42;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1080px;padding-top:2.1rem;padding-bottom:3rem;}
[data-testid="stToolbar"] {opacity:.55;}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {color:#142d42;}
[data-testid="stWidgetLabel"] p {font-weight:650;font-size:.92rem;line-height:1.55;}
[data-testid="stCaptionContainer"] p {color:#52677a;}
[data-testid="stForm"] {background:#fff;border:1px solid #dce6ec;border-radius:24px;padding:1.35rem 1.55rem 1.45rem;box-shadow:0 12px 38px #254a5c0a;}
[data-baseweb="select"] > div,[data-baseweb="input"] {background:#f7fafb !important;border-color:#d9e5eb !important;color:#142d42 !important;border-radius:12px !important;}
[data-baseweb="select"] span,[data-baseweb="select"] input,[data-baseweb="input"] input {color:#142d42 !important;}
[data-testid="stNumberInput"] button {background:#e9f2f2 !important;color:#124c50 !important;}
.stButton button,.stDownloadButton button,.stFormSubmitButton button {border-radius:12px;min-height:46px;font-weight:700;border:1px solid #cddde1;}
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"] {background:#087f78!important;color:#fff!important;border:none;box-shadow:0 6px 16px #087f7826;}
.stButton button[kind="primary"] p,.stFormSubmitButton button[kind="primary"] p {color:#fff!important;}
.stButton button[kind="secondary"],.stDownloadButton button {background:#fff;color:#173b49;}
.brand {display:flex;align-items:center;gap:10px;font-size:22px;font-weight:800;letter-spacing:-.6px;color:#17394b;padding:6px 0 12px;}
.brand em {font-size:11px;letter-spacing:1.5px;font-weight:700;font-style:normal;color:#63808a;}
.logo {background:#0b786f;border-radius:12px;width:38px;height:38px;display:grid;place-items:center;color:white;flex-shrink:0;}
.hero {position:relative;overflow:hidden;background:linear-gradient(125deg,#122d46,#11535e 70%,#0c8379);border-radius:26px;padding:32px 34px 30px;color:white;box-shadow:0 18px 40px #12485b20;margin:3px 0 16px;}
.hero h1 {color:#fff!important;font-size:clamp(29px,4.1vw,47px);line-height:1.15;letter-spacing:-.8px;font-weight:760;margin:12px 0;max-width:660px;padding:0;}
.hero p {color:#d7eceb!important;font-size:15px;line-height:1.8;max-width:620px;margin:0 0 18px;}
.hero .tag {display:inline-block;border:1px solid #88cec377;color:#d5f8ee;border-radius:40px;padding:6px 12px;font-size:11px;letter-spacing:.5px;font-weight:700;}
.hero .pulse {position:absolute;inset-inline-end:20px;top:26%;width:180px;opacity:.23;pointer-events:none;}
.hero .orb {position:absolute;inset-inline-end:-75px;bottom:-155px;width:335px;height:335px;border-radius:50%;border:35px solid #ffffff0c;pointer-events:none;}
.sec {display:flex;gap:13px;align-items:center;padding:5px 0 13px;}
.sec .num {width:41px;height:41px;border-radius:13px;background:#e5f4f0;color:#087970;display:grid;place-items:center;font-size:14px;font-weight:800;flex-shrink:0;}
.sec strong {display:block;font-size:19px;color:#142d42;font-weight:750;}
.sec small {display:block;color:#61778a;font-size:12px;margin-top:3px;}
.strip {display:flex;gap:12px;align-items:center;padding:12px 15px;background:#edf6f5;border-radius:13px;border:1px solid #d8eae6;color:#244a52;font-size:13px;line-height:1.7;margin-bottom:8px;}
.result {border:1px solid #dbe6ec;background:#fff;border-radius:24px;padding:24px;margin:12px 0;box-shadow:0 12px 30px #254a5c0a;}
.result-top {display:flex;gap:22px;align-items:center;justify-content:space-between;flex-wrap:wrap;}
.result .eyebrow {font-size:11px;color:#63788b;font-weight:800;letter-spacing:1px;}
.result h2 {font-size:26px;color:#17364c;margin:7px 0;padding:0;}
.result p {font-size:13px;color:#52677a;line-height:1.7;}
.dial {width:116px;height:116px;border-radius:50%;display:grid;place-items:center;flex-shrink:0;}
.dial-inner {width:94px;height:94px;border-radius:50%;background:#fff;display:flex;flex-direction:column;align-items:center;justify-content:center;direction:ltr;}
.dial-inner strong {font-size:28px;color:#163b4a;line-height:1.1;}
.dial-inner small {font-size:10px;color:#64788a;}
.track {position:relative;height:10px;border-radius:20px;background:#e8eef2;margin:17px 0 12px;direction:ltr;}
.fill {height:100%;border-radius:20px;}
.marker {position:absolute;top:-4px;height:18px;border-left:3px solid #273d50;}
.scale {display:flex;justify-content:space-between;color:#65778a;font-size:11px;direction:ltr;}
.foot {text-align:center;font-size:12px;color:#64788a;padding-top:25px;line-height:1.8;}
@media(max-width:650px){.hero{padding:24px 20px;}.hero .pulse{display:none;}.block-container{padding-top:1.3rem;}[data-testid="stForm"]{padding:1rem;}.result{padding:18px;}}
</style>'''


def main():
    import streamlit as st
    st.set_page_config(page_title='CardioInsight | Heart Health',page_icon='🫀',layout='wide',initial_sidebar_state='collapsed')
    st.markdown(CSS,unsafe_allow_html=True)
    if 'lang' not in st.session_state: st.session_state.lang = 'English'
    if 'demo_mode' not in st.session_state: st.session_state.demo_mode = False
    # The language selector is outside the form; all model values remain in English internally.
    a,b = st.columns([3,1],vertical_alignment='center')
    with a:
        st.markdown('''<div class="brand"><div class="logo"><svg width="25" height="25" viewBox="0 0 32 32" fill="none"><path d="M16 27S3 19 3 10a7 7 0 0 1 13-3 7 7 0 0 1 13 3c0 9-13 17-13 17Z" stroke="white" stroke-width="2"/><path d="M4 15h7l3-5 4 10 3-5h7" stroke="white" stroke-width="2" stroke-linejoin="round"/></svg></div><div>CardioInsight <em> / AI LAB</em></div></div>''',unsafe_allow_html=True)
    with b:
        st.selectbox('Language / اللغة',['English','العربية'],key='lang',label_visibility='collapsed')
    ar = st.session_state.lang == 'العربية'
    def tr(en,arabic): return arabic if ar else en
    if ar:
        st.markdown('''<style>.hero,.sec,.strip,.result,.foot {direction:rtl;text-align:right;}.foot{text-align:center;}[data-testid="stWidgetLabel"]{direction:rtl;text-align:right;}[data-testid="stMarkdownContainer"] p{direction:rtl;}[data-testid="stCaptionContainer"]{direction:rtl;text-align:right;}[data-baseweb="select"]{direction:rtl;}input[type="number"]{direction:ltr;text-align:right;}</style>''',unsafe_allow_html=True)
    @st.cache_resource(show_spinner=False)
    def get_model(): return load_bundle()
    try:
        bundle, mismatches = get_model()
    except Exception as exc:
        st.error(tr('Could not load the trained model. Place the original joblib file beside this script and use the training environment.','تعذر تحميل الموديل. ضع ملف joblib الأصلي بجانب هذا الملف واستخدم بيئة التدريب.'))
        st.code(f'{type(exc).__name__}: {exc}')
        st.stop()
    st.markdown(f'''<div class="hero"><div class="orb"></div><svg class="pulse" viewBox="0 0 180 90" fill="none"><path d="M0 47H40l12-19 13 36L83 8l18 73 16-34h63" stroke="white" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg><span class="tag">{tr('MACHINE LEARNING · ACADEMIC PROJECT','ذكاء اصطناعي · مشروع أكاديمي')}</span><h1>{tr('A clearer view of<br>heart health data.','رؤية أوضح لبيانات<br>صحة القلب.')}</h1><p>{tr('Complete a short questionnaire to see how our trained model classifies heart disease history.','أجب عن الاستبيان لتتعرف على تصنيف النموذج المدرب لتاريخ الإصابة بأمراض القلب.')}</p></div>''',unsafe_allow_html=True)
    st.markdown(f'<div class="strip">{tr("Research prototype only • Not a diagnosis or a future risk estimate. For urgent chest pain or severe breathlessness, seek emergency care.","نموذج بحثي فقط، وليس تشخيصًا أو توقعًا لخطر مستقبلي. عند ألم الصدر الحاد أو ضيق التنفس الشديد، اطلب الرعاية الطارئة.")}</div>',unsafe_allow_html=True)
    if mismatches:
        with st.expander(tr('Model environment notice','تنبيه بيئة تشغيل الموديل')):
            st.warning(tr(f'Trained with scikit-learn {", ".join(mismatches)}; running {sklearn.__version__}. Matching versions are recommended.','إصدار مكتبة التدريب مختلف عن إصدار التشغيل. يُفضل استخدام نفس إصدار التدريب.'))
            st.caption(f'Training: {", ".join(mismatches)} | Current: {sklearn.__version__}')
    def reset(demo=False):
        for key in FEATURES:
            st.session_state['q_'+key] = DEMO[key] if demo else None
        st.session_state.demo_mode = demo
        st.session_state.pop('last_result',None)
    left,right=st.columns([2,1],vertical_alignment='center')
    with left:
        st.markdown('### '+tr('Your assessment','استبيان التقييم'))
        st.caption(tr('3 sections · 17 required inputs · No name or contact details','3 أقسام · 17 إجابة مطلوبة · بدون اسم أو بيانات تواصل'))
    with right:
        d,r=st.columns(2)
        d.button(tr('Try demo','تجربة مثال'),on_click=reset,args=(True,),use_container_width=True)
        r.button(tr('Reset','مسح'),on_click=reset,args=(False,),use_container_width=True)
    if st.session_state.demo_mode:
        st.info(tr('Demo answers are fictional. Replace all answers for your own assessment.','هذه إجابات افتراضية للتجربة. استبدلها جميعًا بإجاباتك عند الاستخدام.'))
    st.caption(tr('Choose language before filling the form; changing it may discard unsubmitted answers.','اختر اللغة قبل تعبئة الاستبيان؛ تغييرها قد يؤدي إلى فقد الإجابات غير المرسلة.'))
    answers={}
    with st.form('assessment',clear_on_submit=False):
        for i,(num,en,arabic,sub,subar,keys) in enumerate(SECTIONS):
            if i: st.divider()
            st.markdown(f'<div class="sec"><div class="num">{num}</div><div><strong>{tr(en,arabic)}</strong><small>{tr(sub,subar)}</small></div></div>',unsafe_allow_html=True)
            cols=st.columns(2)
            for j,key in enumerate(keys):
                en,arabic,spec,help_en,help_ar=FIELDS[key]
                with cols[j%2]:
                    label=tr(en,arabic)
                    help_text=tr(help_en,help_ar) or None
                    if isinstance(spec,list):
                        answers[key]=st.selectbox(label,spec,index=None,placeholder=tr('Select an answer','اختر إجابة'),format_func=lambda x: AR.get(x,x) if ar else x,key='q_'+key,help=help_text)
                    else:
                        lo,hi,step=spec
                        answers[key]=st.number_input(label,min_value=lo,max_value=hi,step=step,value=None,placeholder=tr('Enter a value','أدخل القيمة'),key='q_'+key,help=help_text,format='%.2f' if key=='BMI' else '%d')
        st.divider()
        submitted=st.form_submit_button(tr('Analyze my answers  →','تحليل الإجابات'),type='primary',use_container_width=True)
    if submitted:
        st.session_state.pop('last_result',None)
        missing=[tr(FIELDS[k][0],FIELDS[k][1]) for k in FEATURES if answers.get(k) is None]
        if missing:
            st.error(tr('Please complete: ','يرجى استكمال: ')+ ' · '.join(missing))
        else:
            try:
                with st.spinner(tr('Running the trained model…','جاري تشغيل الموديل…')):
                    output=predict(bundle,answers)
                st.session_state.last_result={'result':output,'answers':dict(answers),'demo':st.session_state.demo_mode}
            except Exception as exc:
                st.error(tr('Prediction could not be completed. Check inputs and model versions.','تعذر إتمام التنبؤ. راجع البيانات وإصدار الموديل.'))
                st.caption(type(exc).__name__+': '+str(exc))
    saved=st.session_state.get('last_result')
    if saved:
        result=saved['result']; score=result['score']; threshold=result['threshold']; positive=result['class']==1
        color='#bd6a27' if positive else '#087f78'
        title=tr('Positive model classification','تصنيف النموذج: إيجابي') if positive else tr('Negative model classification','تصنيف النموذج: سلبي')
        desc=tr('The score reaches the model decision threshold.','الدرجة بلغت حد التصنيف المحدد للموديل.') if positive else tr('The score is below the model decision threshold.','الدرجة أقل من حد التصنيف المحدد للموديل.')
        st.markdown('### '+tr('Assessment result','نتيجة التقييم'))
        st.caption(tr('Last submitted answers. Submit again after any changes.','النتيجة تخص آخر إجابات تم إرسالها. أعد التحليل بعد أي تعديل.'))
        if saved['demo']: st.caption(tr('Demo example · fictional inputs','مثال تجريبي · إجابات افتراضية'))
        st.markdown(f'''<div class="result"><div class="result-top"><div><div class="eyebrow">{tr('MODEL OUTPUT','مخرجات الموديل')} / CLASS {result['class']}</div><h2>{title}</h2><p>{desc}</p></div><div class="dial" style="background:conic-gradient({color} {score*360:.2f}deg,#e8eef2 0deg)"><div class="dial-inner"><strong>{score:.3f}</strong><small>{tr('Model score','درجة النموذج')}</small></div></div></div><div class="track"><div class="fill" style="background:{color};width:{score*100:.3f}%"></div><div class="marker" style="left:{threshold*100:.3f}%"></div></div><div class="scale"><span>0</span><span>{tr('Threshold','حد التصنيف')} {threshold:.2f}</span><span>1</span></div><p>{tr('Uncalibrated model score — not a percentage chance of heart disease.','درجة غير معايرة، وليست نسبة احتمال الإصابة بمرض القلب.')}</p></div>''',unsafe_allow_html=True)
        st.warning(tr('This classification cannot confirm or rule out disease. Do not use it to decide on treatment or screening.','هذا التصنيف لا يثبت وجود المرض أو ينفيه، ولا يُستخدم لاتخاذ قرارات علاجية أو قرارات الفحص.'))
        with st.expander(tr('Review submitted answers','مراجعة الإجابات المرسلة')):
            rows=[{tr('Question','السؤال'):tr(FIELDS[k][0],FIELDS[k][1]),tr('Answer','الإجابة'):str(AR.get(v,v) if ar else v)} for k,v in saved['answers'].items()]
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        report={'project':'CardioInsight','demo':saved['demo'],'model':result,'answers':saved['answers'],'note':'Academic survey classification only; not a diagnosis or future risk probability.'}
        st.download_button(tr('Download result (JSON)','تحميل النتيجة (JSON)'),json.dumps(report,ensure_ascii=False,indent=2),file_name='cardioinsight_result.json',mime='application/json',use_container_width=True)
    with st.expander(tr('About the model & its limitations','عن الموديل وحدوده')):
        st.write(tr('HistGradientBoosting classifier · 17 inputs · BRFSS-based survey data. The supplied notebook reports ROC-AUC 0.841 and recall 48.79% at threshold 0.74. The threshold was selected using the test set, so these are not independent validation results. Fairness and applicability to other populations are unverified.','الموديل HistGradientBoosting ويستخدم 17 متغيرًا من استبيان BRFSS. سجل ملف التدريب ROC-AUC بقيمة 0.841 واستدعاء 48.79% عند حد 0.74. تم اختيار الحد على بيانات الاختبار؛ لذلك لا تُعد النتائج تحققًا مستقلًا. لم يتم التحقق من العدالة أو التعميم على مجتمعات أخرى.'))
        st.caption(tr('Answers remain in this session; the app does not create a database or store patient identities.','الإجابات تبقى في الجلسة الحالية؛ لا ينشئ التطبيق قاعدة بيانات ولا يخزن هويات المرضى.'))
    st.markdown(f'<div class="foot">CardioInsight · {tr("Academic machine learning project · Not a medical device","مشروع أكاديمي للذكاء الاصطناعي · ليس جهازًا طبيًا")}</div>',unsafe_allow_html=True)


def self_test():
    bundle, versions=load_bundle()
    high=dict(DEMO,AgeCategory='80 or older',Sex='Male',BMI=35.0,Smoking='Yes',Diabetic='Yes',Stroke='Yes',GenHealth='Poor',DiffWalking='Yes',KidneyDisease='Yes',PhysicalActivity='No',PhysicalHealth=30)
    a=predict(bundle,DEMO); b=predict(bundle,high)
    assert a['class']==0 and b['class']==1,(a,b)
    try: predict(bundle,dict(DEMO,BMI=None))
    except ValueError: pass
    else: raise AssertionError('Missing value was not rejected')
    print(json.dumps({'demo':a,'second_example':b,'training_versions':versions,'runtime':sklearn.__version__,'missing_value_check':'passed'},indent=2))

if __name__=='__main__':
    if '--self-test' in sys.argv: self_test()
    else: main()
