# مراجعة السكاشن وربطها بالمشروع

تمت قراءة كود النوتبوكات الخمسة من Google Colab للقراءة فقط؛ لم تُشغّل الخلايا ولم تُعدّل ملفات المدرس. لم تُراجع عروض PowerPoint أو محتويات Docs.rar في هذه الجولة.

| السكشن | ما ظهر فعليًا في الكود | تطبيقه في المشروع |
|---|---|---|
| [2](https://classroom.google.com/c/ODg4OTE1NjYwNTY1/m/ODg4OTE1NjYwNTc5/details) | split، NLTK word_tokenize وsent_tokenize، NLTK English stopwords، spaCy is_alpha/is_stop | جعل المعالجة واحدة للاستعلام والمستند |
| [3](https://classroom.google.com/c/ODg4OTE1NjYwNTY1/m/ODg4OTE1NjYwNTgy/details) | Porter/Snowball/Lancaster؛ spaCy وWordNetLemmatizer وPOS | اختيار Porter كأساس وتجربة البدائل ضمن التقييم |
| [4](https://classroom.google.com/c/ODg4OTE1NjYwNTY1/m/ODg4OTE1NjYwNTg0/details) | Term-document matrix، Boolean AND/OR، inverted index باستخدام dict وقوائم المستندات | بناء فهرس كلمات كاملة وتسجيل TF |
| [5](https://classroom.google.com/c/ODg4OTE1NjYwNTY1/m/ODg4OTE1NjYwNTg1/details) | requests وBeautifulSoup؛ استخراج p؛ متابعة روابط وحفظ TXT | collect_documents.py يجمع صفحات فعلية ويحفظ TXT وJSON |
| [6 و7](https://classroom.google.com/c/ODg4OTE1NjYwNTY1/m/ODg4OTE1NjYwNTg3/details) | TF = count/docLength، IDF = ln(N/df)، cosine بـnumpy، ترتيب تنازلي | يجب توضيح اختيار معادلة الأوزان ومجال المتجهات |

## فروق يجب فهمها

- صورة المشروع تستخدم `(1 + log(tf)) * log(N/df)`؛ السكشن يستخدم `(count/docLength) * ln(N/df)`. الواجهة الحالية تستخدم صيغة الصورة، ولا ندّعي أنها نسخة مطابقة لحسابات السكشن.
- مثال الترتيب في السكشن يبني متجهات على كلمات الاستعلام فقط. الواجهة تستخدم كامل مفردات المجموعة في طول متجه المستند، وهو اختلاف يؤثر في النتائج. لا يُخلط التقييمان في جدول المقارنة.
- أمثلة السكشن تحتوي على أخطاء أسماء ظاهرة مثل `getIDF` مقابل `get_IDFs` و`doc_term_matrix` مقابل `term_doc_matrix`، وسطر `spacy.('en_core_web_sm')`. لا تُنسخ هذه الأخطاء في المشروع.
- فحص `term in doc` في مثال المصفوفة قد يطابق جزءًا من كلمة؛ الفهرس في المشروع يطابق tokens كاملة.
- تقريب TF إلى منزلتين أثناء الحساب قد يحذف كلمات نادرة في المستندات الطويلة. نحتفظ بالدقة الكاملة ونقرّب للعرض فقط.
- كود الزحف التعليمي يكتفي بخمسة روابط وقد يكرر الرابط؛ الجامع الجديد يزيل تكرار الروابط والنص المتطابق، ويتحقق من HTTP ونطاق الروابط وrobots.txt.

## مجموعة المستندات

المصادر المختارة هي توثيق Python الرسمي وPython Enhancement Proposals. المستند = صفحة HTML كاملة، وليس فقرة جرى فصلها لزيادة العدد. النص إنجليزي؛ ابحث بكلمات مثل `asyncio`, `database`, `type annotations`, `packaging`, `unicode`. لا توجد ترجمة تلقائية للاستعلام العربي.

المجموعة ليست مستندات السكاشن أو ملفات الطلاب. إنها مجموعة عامة جُمعت لتنفيذ خطوة Crawling. لكل سجل عنوان ونص ورابط ومصدر ومعرف وSHA-256 وعدد كلمات ووقت الجمع. إزالة التكرار للنص المتطابق بعد توحيد المسافات وحالة الأحرف فقط؛ قد تبقى صفحات متشابهة موضوعيًا. PEPs تشمل مقترحات تاريخية ومرفوضة وليست كلها وصفًا للسلوك الحالي.

العدد النهائي الموثق موجود في `corpus/collection-report.json`. لا تعني كثرة المستندات جودة البحث؛ يجب إكمال أحكام الصلة والتقييم على مجموعة ثابتة.
