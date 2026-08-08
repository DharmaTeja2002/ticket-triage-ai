"""
Support Ticket Classifier & Triage Pipeline
Simple ML pipeline using TF-IDF + Logistic Regression / Naive Bayes.
"""

import re
import string
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

STOP_WORDS = set(stopwords.words('english'))

# Keywords to flag urgent SLA tickets
URGENT_KEYWORDS = {
    'down', 'urgent', 'asap', 'critical', 'emergency', 'broken', 
    'crash', 'crashed', 'outage', 'stolen', 'error 500', 'breach', 
    'locked out', 'immediately', 'failure'
}

def get_raw_dataset() -> pd.DataFrame:
    """Returns sample labeled support tickets across 4 categories."""
    data = [
        # Billing (40 samples)
        ("Unexpected charge on monthly invoice", "Double charge of $49.99 on my account invoice. Please refund duplicate transaction.", "Billing"),
        ("Requesting VAT receipt for purchase", "Where can I download official tax invoice receipt for my subscription billing?", "Billing"),
        ("Credit card payment failed", "My payment failed during checkout billing. Is there a payment gateway issue?", "Billing"),
        ("Update payment method on account", "How do I change my credit card payment details before next billing cycle?", "Billing"),
        ("Refund status inquiry", "Cancelled subscription 3 days ago. When will refund credit show up on card?", "Billing"),
        ("Incorrect pricing tier applied", "Upgraded to Enterprise by mistake and billed $299 instead of Pro $29 invoice.", "Billing"),
        ("Annual discount request", "Do you offer annual billing discount and pricing receipts for non-profits?", "Billing"),
        ("Subscription auto-renewed unexpectedly", "My plan auto-renewed payment without notice. Requesting full refund on card.", "Billing"),
        ("Invoice address update", "Please update company address listed on billing invoice #INV-9402.", "Billing"),
        ("Overcharged on additional user seats", "Added 2 team seats but charged for 10 seats on invoice. Please adjust bill.", "Billing"),
        ("Payment portal throwing error", "When I enter credit card details it says Payment Processor Unavailable.", "Billing"),
        ("Dispute transaction charge", "Unknown charge of $150 from your service on my credit card statement.", "Billing"),
        ("Failed billing renewal attempt", "Received email saying renewal failed. Need to update payment card details.", "Billing"),
        ("Receipt for expense report", "Need itemized receipt invoice for monthly software subscription charge.", "Billing"),
        ("Change billing currency", "Can I switch billing currency from USD to EUR for future invoices?", "Billing"),
        ("Billing contact email change", "Please send monthly invoice receipts to accounting@company.com instead.", "Billing"),
        ("Late payment fee question", "Was charged a late fee on unpaid invoice. Can this fee be waived?", "Billing"),
        ("Pro-rated refund calculation", "If I downgrade plan mid-month do I get a pro-rated refund credit?", "Billing"),
        ("Duplicate payment charge", "Charged twice for single purchase order. Need immediate refund on card.", "Billing"),
        ("Tax exempt billing status", "Our business is tax-exempt. How do we remove sales tax from invoices?", "Billing"),
        ("Card expiring soon notification", "My credit card expires next month. How do I update billing payment info?", "Billing"),
        ("Invoice payment terms inquiry", "Do you support Net-30 payment terms for enterprise billing invoices?", "Billing"),
        ("Chargeback inquiry", "My bank initiated a chargeback for duplicate transaction on invoice.", "Billing"),
        ("Upgrade plan cost breakdown", "What is total cost including taxes to upgrade to business plan billing?", "Billing"),
        ("Subscription cancellation refund", "Requesting refund after cancelling annual subscription after 2 days.", "Billing"),
        ("Payment confirmation email missing", "Paid invoice via credit card but haven't received payment receipt email.", "Billing"),
        ("Unrecognized charge on statement", "Statement shows charge from your company but I didn't authorize payment.", "Billing"),
        ("Billing dashboard portal link", "Where in settings can I view full billing history and download receipts?", "Billing"),
        ("Coupon code billing discount", "Promotional discount code was not applied during checkout payment.", "Billing"),
        ("Annual vs monthly billing invoice", "Switched from monthly to annual billing but invoice shows old pricing.", "Billing"),
        ("Refund for unused credits", "Can unused account credits be refunded back to my credit card?", "Billing"),
        ("Declined payment transaction", "Debit card declined for monthly renewal. Please retry payment charge.", "Billing"),
        ("Invoice PO number missing", "Need PO number #PO-8812 added to official PDF invoice receipt.", "Billing"),
        ("Multiple card payments", "Can we split subscription billing payment across two credit cards?", "Billing"),
        ("Charge breakdown inquiry", "Need line-item breakdown of additional fees on latest monthly invoice.", "Billing"),
        ("Refund processing timeframe", "How many business days does payment refund take to post on credit card?", "Billing"),
        ("Billing contact person update", "Update billing primary contact name and address for invoices.", "Billing"),
        ("Subscription payment retry", "Please re-attempt charging my credit card for failed monthly invoice.", "Billing"),
        ("Overpaid invoice credit", "We accidentally overpaid invoice #1024. Can balance apply to next bill?", "Billing"),
        ("Automatic invoice emailing", "Can monthly invoice receipts be automatically emailed to finance team?", "Billing"),

        # Technical (40 samples)
        ("API returning 500 Internal Server Error", "Production API started throwing 500 internal server error continuously.", "Technical"),
        ("System down - unable to login", "App portal is completely down with server error. Login failing for team.", "Technical"),
        ("Dashboard loading spinner freezes", "Navigating to analytics dashboard freezes browser page without loading data.", "Technical"),
        ("Database connection timeout error", "Error: Connection timed out to primary DB replica. Backend server failing.", "Technical"),
        ("Mobile app crashes on startup", "Since updating to v3.2.1 on iOS, mobile app crashes immediately on open.", "Technical"),
        ("Password reset link not working", "Requested password reset link but link yields 404 Invalid Token error page.", "Technical"),
        ("Webhooks failing to trigger on event", "Events fire on frontend but webhook endpoints do not receive API payload.", "Technical"),
        ("High latency on search endpoint", "Search API query response latency increased from 200ms to 8 seconds.", "Technical"),
        ("SSL certificate expired error", "Browser blocking domain with NET::ERR_CERT_DATE_INVALID SSL error.", "Technical"),
        ("Memory leak in background worker", "Worker service RAM climbs to 100% until container OOM crashes server.", "Technical"),
        ("CSV data export corrupted", "Exported CSV file has missing columns and corrupted character encoding.", "Technical"),
        ("SSO Integration throwing SAML error", "Single Sign-On SSO login via Okta fails with SAML Signature Invalid error.", "Technical"),
        ("Rate limit 429 Too Many Requests", "API integration hitting rate limit 429 error during batch data sync.", "Technical"),
        ("Bug in user profile settings form", "Saving profile updates throws JS error in browser console and fails.", "Technical"),
        ("Third party integration sync failing", "Salesforce integration sync failed with status 403 Forbidden error.", "Technical"),
        ("File upload size limit error", "Uploading 5MB PDF throws file size limit error even though limit is 20MB.", "Technical"),
        ("DNS resolution failure for domain", "Custom domain DNS records fail to resolve. Website unreachable.", "Technical"),
        ("WebSocket connection disconnects", "Real-time WebSocket connection keeps dropping every 30 seconds with error.", "Technical"),
        ("CPU spike on application server", "Server CPU usage at 100% causing slow response times and timeout errors.", "Technical"),
        ("GraphQL query syntax error", "GraphQL API endpoint returning syntax error on nested query fetch.", "Technical"),
        ("Cache invalidation bug", "Stale data displayed in UI due to Redis cache invalidation failure.", "Technical"),
        ("Docker container crash loop", "Production Kubernetes pod stuck in CrashLoopBackOff state after deploy.", "Technical"),
        ("Authentication token expired", "JWT auth token expires prematurely causing forced logout during session.", "Technical"),
        ("Microservice connection error", "Auth service unable to communicate with User service over gRPC port.", "Technical"),
        ("Broken image links on dashboard", "Images fail to render and show broken image icons on app dashboard.", "Technical"),
        ("Search index out of sync", "Newly created items do not appear in Elasticsearch query results.", "Technical"),
        ("CORS policy header missing", "Browser blocking API requests due to missing Access-Control-Allow-Origin header.", "Technical"),
        ("Environment variable config error", "App crash on startup due to missing DATABASE_URL environment variable.", "Technical"),
        ("Session state lost on refresh", "Refreshing web page loses user session state and redirects to login.", "Technical"),
        ("S3 bucket permission denied", "File download fails with 403 Access Denied on AWS S3 storage bucket.", "Technical"),
        ("Slow SQL query performance", "Database query execution taking 15 seconds causing backend timeout.", "Technical"),
        ("JavaScript console TypeError", "Uncaught TypeError: Cannot read properties of undefined in bundle.js.", "Technical"),
        ("Kafka consumer lag high", "Event streaming pipeline lagging behind with high queue backlog.", "Technical"),
        ("Git integration webhook error", "GitHub push events not triggering automated CI/CD deployment build.", "Technical"),
        ("Mobile push notifications failing", "APNS push notifications not delivering to iOS devices after update.", "Technical"),
        ("Garbled text in PDF generator", "PDF export generates blank pages and unreadable garbled font characters.", "Technical"),
        ("Background cron job failure", "Scheduled nightly data backup job failed with non-zero exit code.", "Technical"),
        ("Browser compatibility bug in Safari", "Layout breaks completely when viewed in Safari on macOS.", "Technical"),
        ("API authentication failure", "Valid API key returning 401 Unauthorized response from server.", "Technical"),
        ("Memory overflow in data parser", "Parsing large JSON payload throws OutOfMemory heap allocation error.", "Technical"),

        # HR (40 samples)
        ("PTO accrual balance discrepancy", "Workday portal shows 4 days PTO leave left, but I only used 2 days.", "HR"),
        ("Health insurance coverage enrollment", "How do I add my dependent child to dental health insurance benefits?", "HR"),
        ("Direct deposit bank account update", "Need to change bank routing number for upcoming paycheck direct deposit.", "HR"),
        ("Request for employment verification letter", "Applying for mortgage and need proof of employment letter signed by HR.", "HR"),
        ("Expense report reimbursement delayed", "Expense report #EXP-8812 submitted 3 weeks ago is still unapproved by HR.", "HR"),
        ("Maternity leave policy inquiry", "Where can I find policy documentation on parental maternity leave duration?", "HR"),
        ("Remote work policy guidelines", "Is there an updated remote work policy for employees moving out of state?", "HR"),
        ("401k employer match question", "How long does employer 401k matching take to show in Fidelity account?", "HR"),
        ("W-2 tax form request", "Need a copy of my W-2 tax form for last year tax filing.", "HR"),
        ("Performance review schedule inquiry", "When does the Q3 performance review window open for manager feedback?", "HR"),
        ("New employee onboarding checklist", "New hire started today but has not received HR welcome kit or badge access.", "HR"),
        ("Tuition assistance program query", "Does company offer tuition reimbursement for ongoing master's degree courses?", "HR"),
        ("Commuter benefits card replacement", "My transit commuter debit card was declined. Need replacement HR card.", "HR"),
        ("Exit interview process steps", "What are required paperwork steps for completing exit formalities next Friday?", "HR"),
        ("Internal job transfer application", "How do I apply internally for open Product Manager role on HR portal?", "HR"),
        ("Sick leave policy documentation", "How many paid sick days do full-time employees accrue per year?", "HR"),
        ("Job title change request", "Manager approved title change to Senior Engineer. How to update HR records?", "HR"),
        ("Payroll paycheck missing bonus", "Quarterly sales bonus was not included in latest paycheck direct deposit.", "HR"),
        ("FMLA leave eligibility inquiry", "Am I eligible for Family Medical Leave Act leave for upcoming surgery?", "HR"),
        ("Employee referral bonus payout", "Referred engineer was hired 3 months ago. When is referral bonus paid?", "HR"),
        ("Life insurance beneficiary update", "How do I update primary beneficiary details on company life insurance?", "HR"),
        ("Manager training program sign up", "Where can I register for upcoming leadership and management training workshop?", "HR"),
        ("Flexible spending account FSA query", "What is deadline for submitting FSA healthcare expense claims?", "HR"),
        ("Workday password reset HR", "Locked out of Workday HR portal and unable to access paystubs.", "HR"),
        ("Holiday calendar schedule", "Is official company holiday calendar for next calendar year published yet?", "HR"),
        ("Employee ID card replacement", "Lost my security building access badge. How do I get a replacement ID card?", "HR"),
        ("Bereavement leave policy", "What is company policy regarding paid bereavement leave days?", "HR"),
        ("Emergency contact info update", "Need to update emergency contact telephone number in HR employee file.", "HR"),
        ("Overtime pay calculation question", "Hourly rate overtime pay on last week paycheck seems calculated wrong.", "HR"),
        ("Disability insurance claim form", "Where can I download short-term disability claim application form?", "HR"),
        ("Relocation allowance reimbursement", "Submitting receipts for approved new hire relocation expense reimbursement.", "HR"),
        ("Sabbatical leave policy query", "What are tenure requirements to take unpaid sabbatical leave?", "HR"),
        ("Stock option equity grant vesting", "Where can I view my equity stock option vesting schedule and grant letter?", "HR"),
        ("Workplace harassment policy report", "How do I submit confidential inquiry regarding workplace conduct guidelines?", "HR"),
        ("Paystub PDF download issue", "Unable to download digital paystub PDFs from payroll portal.", "HR"),
        ("Dental insurance claim status", "Submitted dental claim last month but haven't received reimbursement status.", "HR"),
        ("Paternity leave application form", "Filing paperwork for 4 weeks paid paternity leave after baby birth.", "HR"),
        ("Salary review process timeline", "When do annual merit salary increases take effect following performance reviews?", "HR"),
        ("Employee perks and discounts", "How do employees access corporate gym membership discounts?", "HR"),
        ("Part-time to full-time status change", "Manager approved transition to full-time. Need HR status change form.", "HR"),

        # General (40 samples)
        ("Office opening hours during holidays", "What are support team office hours during upcoming Labor Day weekend?", "General"),
        ("Feature request: Dark mode support", "Would love to see a dark mode theme option in user interface.", "General"),
        ("Partnership and sponsorship proposal", "University tech club inquiring about hackathon sponsorship opportunities.", "General"),
        ("Feedback on new dashboard layout", "Updated navigation bar layout is clean and intuitive. Good job UX team.", "General"),
        ("Update company mailing address", "Where can we update public company mailing address on contact page?", "General"),
        ("General inquiry about product roadmap", "Are there plans to release a native Linux app desktop client later this year?", "General"),
        ("Press and media kit request", "Writing news article and need official press assets, logos, and media kit.", "General"),
        ("Community forum account issue", "Registered for user forum but haven't received account confirmation email.", "General"),
        ("Vendor security questionnaire inquiry", "Our security team needs your SOC2 audit report and security questionnaire.", "General"),
        ("Newsletter unsubscribe request", "Please unsubscribe my email address from weekly marketing newsletter emails.", "General"),
        ("Conference booth meeting request", "Will your team have a representative booth at Cloud Summit in Chicago?", "General"),
        ("General question on trial period", "How many days are included in free trial before account converts to paid?", "General"),
        ("Customer feedback survey submission", "Completed annual user survey. Overall product experience has been great.", "General"),
        ("Brand guideline logo usage", "Need brand guidelines on using company logo on partner website page.", "General"),
        ("Demo request for sales team", "Would like to schedule live product demo for our executive leadership team.", "General"),
        ("Public API documentation inquiry", "Where can I find public API reference documentation and code examples?", "General"),
        ("Office location and parking info", "Visiting corporate headquarters next week. What are visitor parking rules?", "General"),
        ("Case study participation inquiry", "Interested in participating as a customer case study for your blog.", "General"),
        ("Feature request: Export to Excel", "Requesting feature to export table data directly to XLSX Excel format.", "General"),
        ("Terms of service clarification", "Question regarding section 4 of terms of service agreement regarding data ownership.", "General"),
        ("Privacy policy inquiry GDPR", "How can I request full deletion of my personal data under GDPR compliance?", "General"),
        ("Podcast interview request", "Host of tech podcast inviting your CEO for a 30-minute interview episode.", "General"),
        ("Beta tester program sign up", "How can our team sign up to test upcoming unreleased product features?", "General"),
        ("Change account owner name", "Need to transfer primary account ownership to another team member email.", "General"),
        ("User group meetups schedule", "Are there local user group meetups organized in San Francisco area?", "General"),
        ("Language translation support", "Are there plans to localize user interface into Spanish and French?", "General"),
        ("Product release release notes", "Where can I read detailed release notes for latest software version update?", "General"),
        ("Customer support SLA response times", "What are guaranteed support ticket response time SLAs for standard plans?", "General"),
        ("Affiliate program inquiry", "Do you offer an affiliate referral program for technology bloggers?", "General"),
        ("Website accessibility compliance", "Is website WCAG 2.1 AA accessible for screen reader users?", "General"),
        ("Request for product brochure PDF", "Can you send sales brochure PDF outlining key product features and tiers?", "General"),
        ("Unsubscribe from product updates", "How do I turn off product update notification emails in account settings?", "General"),
        ("Company status page URL", "Where can we check real-time system status and scheduled maintenance notices?", "General"),
        ("Feature request: Keyboard shortcuts", "Adding custom keyboard shortcuts would greatly speed up power user workflows.", "General"),
        ("Webinar recording link request", "Missed yesterday live product training webinar. Is recording available?", "General"),
        ("General inquiry on data hosting", "In which geographic cloud region is customer data stored by default?", "General"),
        ("Copyright permission request", "Requesting permission to reprint diagram from whitepaper in educational textbook.", "General"),
        ("Third party security audit", "Can enterprise customers request copy of third-party penetration test summary?", "General"),
        ("Job opening inquiry", "Where can I view current engineering job openings and career opportunities?", "General"),
        ("General support feedback", "Support agent John was extremely helpful resolving my issue. Great service!", "General")
    ]
    df = pd.DataFrame(data, columns=["subject", "body", "category"])
    df["full_text"] = df["subject"] + " " + df["body"]
    return df

def clean_text(text: str) -> str:
    """Preprocess text: lowercasing, strip URLs/punctuation/numbers, remove stopwords."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+|\S+@\S+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(tokens)

class TicketTriagePipeline:
    def __init__(self, model_type: str = 'logistic_regression'):
        self.model_type = model_type
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        if model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=0.1)
        else:
            self.model = LogisticRegression(C=5.0, max_iter=1000, class_weight='balanced')
        self.categories = ['Billing', 'General', 'HR', 'Technical']

    def fit(self, X_text: pd.Series, y: pd.Series):
        X_clean = X_text.apply(clean_text)
        X_vec = self.vectorizer.fit_transform(X_clean)
        self.model.fit(X_vec, y)
        self.categories = list(self.model.classes_)
        return self

    def predict_ticket(self, subject: str, body: str, min_confidence: float = 0.60) -> dict:
        raw_text = f"{subject} {body}".strip()
        cleaned = clean_text(raw_text)
        
        if not cleaned:
            return {
                "subject": subject,
                "body": body,
                "category": "Unclassified",
                "confidence": 0.0,
                "probabilities": {c: 0.0 for c in self.categories},
                "needs_human_review": True,
                "priority": "Normal",
                "reason": "Text is empty or has no word signal."
            }

        vec = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(vec)[0]
        prob_dict = {cat: float(p) for cat, p in zip(self.categories, probs)}
        
        top_idx = int(np.argmax(probs))
        predicted_cat = self.categories[top_idx]
        confidence = float(probs[top_idx])

        # Priority keyword check
        raw_lower = raw_text.lower()
        is_urgent = any(kw in raw_lower for kw in URGENT_KEYWORDS)
        priority = "Urgent" if is_urgent else "Normal"

        needs_review = confidence < min_confidence
        reason = "Confidence < 60%; sent to manual review." if needs_review else "Auto-assigned."

        return {
            "subject": subject,
            "body": body,
            "category": predicted_cat,
            "confidence": round(confidence * 100, 1),
            "probabilities": {c: round(p * 100, 1) for c, p in prob_dict.items()},
            "needs_human_review": needs_review,
            "priority": priority,
            "reason": reason
        }

def train_and_eval():
    df = get_raw_dataset()
    X = df["full_text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    nb = TicketTriagePipeline('naive_bayes').fit(X_train, y_train)
    y_nb = nb.model.predict(nb.vectorizer.transform(X_test.apply(clean_text)))
    acc_nb = accuracy_score(y_test, y_nb)

    lr = TicketTriagePipeline('logistic_regression').fit(X_train, y_train)
    y_lr = lr.model.predict(lr.vectorizer.transform(X_test.apply(clean_text)))
    acc_lr = accuracy_score(y_test, y_lr)

    # Train on full data for predictions
    full_model = TicketTriagePipeline('logistic_regression').fit(X, y)

    return {
        "acc_nb": acc_nb,
        "acc_lr": acc_lr,
        "report_lr": classification_report(y_test, y_lr, output_dict=True),
        "cm_lr": confusion_matrix(y_test, y_lr),
        "classes": list(lr.model.classes_),
        "model": full_model
    }

# 15 Unseen Test Sample Tickets (Mixed Categories)
TEST_SAMPLES = [
    {"subject": "Duplicate billing charge on card", "body": "I was charged twice for order #8841 yesterday. Please refund $34.50 asap."},
    {"subject": "Production API endpoint throwing 500 error", "body": "URGENT: API returns 500 Internal Server Error on /api/v1/users. Database seems down."},
    {"subject": "Direct deposit bank info update", "body": "I want to update my checking account routing number for my payroll direct deposit."},
    {"subject": "Office holiday hours inquiry", "body": "What are the support team office hours during Christmas and New Year week?"},
    {"subject": "System glitch or subscription issue?", "body": "When I clicked update plan, it showed a blank page with error 404. Was I charged or is site broken?"},
    {"subject": "Requesting VAT tax invoice PDF", "body": "Need official itemized PDF invoice receipt for accounting tax filing for order #9912."},
    {"subject": "Server memory leak causing OOM crash", "body": "Background worker RAM utilization spiked to 100% causing container crash loop."},
    {"subject": "Health insurance benefit enrollment", "body": "How do I add my spouse to company medical and dental insurance benefits package?"},
    {"subject": "Feature request: Dark mode theme", "body": "Can you add a dark mode toggle option to the main user settings dashboard?"},
    {"subject": "Credit card declined during plan renewal", "body": "Got an email saying automated monthly renewal payment failed on my debit card."},
    {"subject": "SSO SAML login signature failure", "body": "Single Sign-On authentication via Okta fails with SAML Signature Invalid error."},
    {"subject": "PTO leave balance discrepancy", "body": "Workday portal displays 2 days PTO left but I have not taken any time off this month."},
    {"subject": "Partnership and sponsorship proposal", "body": "Our university tech club would like to partner with your company for hackathon sponsorship."},
    {"subject": "Overcharged on extra user seats", "body": "We added 3 user seats to our workspace but were billed for 15 seats on latest invoice."},
    {"subject": "Password reset link throwing 404 error", "body": "Clicked the password reset link sent to my email but page says Invalid Token 404."}
]

EDGE_SAMPLES = [
    {"subject": "Ambiguous input", "body": "Hey I need help with something."},
    {"subject": "Empty body test", "body": "   "}
]
