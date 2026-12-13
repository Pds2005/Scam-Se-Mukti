"""
Generate the bundled SAMPLE datasets (deterministic, seeded) in the exact formats
the training scripts expect, so the project trains with zero downloads.

  datasets/PhiUSIIL_Phishing_URL_Dataset.csv   URL,label   (1 = legitimate, 0 = phishing, like UCI)
  datasets/spam.csv                            v1,v2       (ham/spam, like the UCI SMS Spam Collection)
  datasets/scammer_conversations.csv           conversation,label (1 = scam, 0 = normal)
  datasets/qr_codes/{benign,malicious}/*.png   QR images that encode URLs

IMPORTANT: this is SYNTHETIC, template-based data meant for demos and for checking that
the pipeline works end to end. Scores measured on it say little about real-world accuracy.
For real data run:  python bootstrap.py --real
"""

import argparse
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))

# --------------------------------------------------------------------------- shared helpers

SYL = ["ka", "vi", "ra", "mo", "sa", "ne", "ta", "li", "ju", "pe", "do", "ba", "shi", "ku", "ma", "ri", "an", "el", "or", "tech",
       "net", "soft", "web", "med", "pay", "go", "fin", "edu", "home", "shop", "food", "trav", "info", "smart", "blue", "green",
       "pune", "desi", "agro", "bio", "cloud", "data", "pixel", "nova", "terra", "sun", "star"]
NAMES = ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Neha", "Karan", "Anjali", "Rohan", "Pooja", "Aditya", "Meera", "Sandeep", "Kavya"]


def _tok(rng, n):
    return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))


def _word(rng):
    return "".join(rng.choice(SYL) for _ in range(rng.randint(2, 3)))


# --------------------------------------------------------------------------- URLs

LEGIT_DOMAINS = [
    "google.com", "wikipedia.org", "github.com", "python.org", "amazon.in", "flipkart.com", "irctc.co.in", "sbi.co.in",
    "hdfcbank.com", "icicibank.com", "npci.org.in", "uidai.gov.in", "incometax.gov.in", "nytimes.com", "bbc.co.uk",
    "microsoft.com", "apple.com", "stackoverflow.com", "mozilla.org", "linkedin.com", "youtube.com", "reddit.com",
    "paypal.com", "netflix.com", "swiggy.com", "zomato.com", "paytm.com", "phonepe.com", "makemytrip.com", "naukri.com",
    "thehindu.com", "indiatimes.com", "coursera.org", "khanacademy.org", "cloudflare.com", "facebook.com", "instagram.com",
    "twitter.com", "whatsapp.com", "dropbox.com", "zoom.us", "slack.com", "medium.com", "quora.com", "ebay.com",
]
LEGIT_TLDS = ["com", "com", "com", "in", "in", "org", "net", "co.in", "io", "edu", "ac.in", "gov.in", "co.uk", "info"]
LEGIT_SUB = ["www", "www", "www", "www", "", "", "support", "docs", "blog", "mail", "accounts", "m", "shop", "app", "help", "news", "login"]
SLUG = ["about", "products", "contact", "pricing", "careers", "blog", "news", "help", "faq", "support", "services", "team",
        "login", "signin", "account", "orders", "cart", "profile", "settings", "download", "docs", "api", "store", "search",
        "update-profile", "reset-password", "verify-email", "secure-checkout", "billing", "invoice", "refund-policy", "offers",
        "privacy", "terms", "how-it-works", "getting-started", "tutorial", "events", "gallery", "reviews", "category", "tags"]
ARTICLE = ["how-to-learn-python-fast", "top-10-travel-spots-in-india", "budget-2024-highlights", "best-street-food-in-pune",
           "interview-tips-for-freshers", "monsoon-trekking-guide", "understanding-mutual-funds", "yoga-for-beginners"]
BRANDS = ["paypal", "sbi", "hdfc", "icici", "amazon", "netflix", "apple", "microsoft", "google", "paytm", "phonepe", "irctc",
          "aadhaar", "incometax", "flipkart", "facebook", "instagram", "whatsapp", "axisbank", "kotak", "airtel", "jio", "dhl", "fedex"]
WORDS = ["login", "verify", "secure", "update", "account", "confirm", "signin", "banking", "kyc", "refund", "unlock", "support",
         "billing", "alert", "reward", "claim", "wallet", "otp", "suspend", "validate", "customer", "service", "official", "online"]
BAD_TLDS = ["xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "online", "site", "icu", "buzz", "live", "info", "work",
            "club", "shop", "vip", "cc", "pw", "link", "support", "cloud"]
MIXED_TLDS = BAD_TLDS + ["com", "com", "com", "net", "in", "co", "org", "app"]
SHORTENERS = ["bit.ly", "tinyurl.com", "cutt.ly", "is.gd", "t.co", "goo.gl", "ow.ly", "rb.gy", "shorturl.at"]


def legit_url(rng):
    if rng.random() < 0.45:
        d = rng.choice(LEGIT_DOMAINS)
    else:
        d = f"{_word(rng)}{'-' + _word(rng) if rng.random() < 0.15 else ''}.{rng.choice(LEGIT_TLDS)}"
    sub = rng.choice(LEGIT_SUB)
    host = f"{sub}.{d}" if sub else d
    scheme = "https" if rng.random() < 0.72 else "http"
    depth = rng.choice([0, 0, 1, 1, 2, 3])
    parts = [rng.choice(SLUG if rng.random() < 0.7 else ARTICLE) for _ in range(depth)]
    if rng.random() < 0.2:
        parts.append(str(rng.randint(1, 99999)))
    path = ("/" + "/".join(parts)) if parts else rng.choice(["", "/"])
    if rng.random() < 0.15 and depth:
        path += rng.choice([".html", ".php", ".aspx"])
    query = rng.choice(["", "", "", "", f"?id={rng.randint(1, 99999)}", f"?q={rng.choice(['news', 'python', 'offers', 'pune'])}&page={rng.randint(1, 9)}",
                        f"?utm_source={rng.choice(['mail', 'twitter', 'ads'])}&utm_campaign={_word(rng)}", f"?ref={_tok(rng, 6)}"])
    port = rng.choice(["", "", "", "", "", "", "", ":8080", ":443"]) if rng.random() < 0.05 else ""
    return f"{scheme}://{host}{port}{path}{query}"


def phishing_url(rng):
    kind = rng.choice(["ip", "brand_tld", "subdomain_chain", "shortener", "at", "hyphen", "long_random", "brand_typo",
                       "brand_com", "kw_path", "random_host", "brand_in_path", "long_hyphen_sub"])
    brand, w1, w2 = rng.choice(BRANDS), rng.choice(WORDS), rng.choice(WORDS)
    tld = rng.choice(MIXED_TLDS)
    scheme = "http" if rng.random() < 0.55 else "https"
    ext = rng.choice(["", "", ".php", ".html", "/index.php", "/login.html"])
    if kind == "ip":
        ip = ".".join(str(rng.randint(1, 254)) for _ in range(4))
        return f"http://{ip}{rng.choice(['', ':8080', ':80'])}/{rng.choice([w1, brand, _word(rng)])}/{w2}{ext}?id={_tok(rng, 8)}"
    if kind == "brand_tld":
        return f"{scheme}://{brand}-{w1}.{tld}/{rng.choice(['', w2, w2 + '/' + _tok(rng, 6)])}"
    if kind == "subdomain_chain":
        return f"{scheme}://{w1}.{brand}.{w2}.{_tok(rng, rng.randint(4, 9))}.{tld}/{w1}{ext}"
    if kind == "shortener":
        return f"{rng.choice(['http', 'https'])}://{rng.choice(SHORTENERS)}/{_tok(rng, rng.randint(5, 8))}"
    if kind == "at":
        return f"{scheme}://{brand}.com@{_tok(rng, 8)}.{tld}/{w1}"
    if kind == "hyphen":
        return f"{scheme}://{brand}-{w1}-{w2}-{rng.randint(10, 99)}.{tld}/"
    if kind == "brand_typo":
        typo = brand.replace("a", "4", 1).replace("o", "0", 1).replace("i", "1", 1).replace("l", "1", 1)
        return f"{scheme}://{rng.choice(['www.', ''])}{typo}-{w1}.{tld}/{w2}?session={_tok(rng, 16)}"
    if kind == "brand_com":
        return f"{scheme}://{brand}{w1}.{rng.choice(['com', 'net', 'in', 'co'])}/{w2}{ext}"
    if kind == "kw_path":
        return f"{scheme}://{_word(rng)}{rng.randint(1, 999)}.{tld}/{w1}/{w2}{ext}"
    if kind == "random_host":
        return f"{scheme}://{_tok(rng, rng.randint(10, 16))}.{tld}/{w1}?token={_tok(rng, 24)}&{w2}=1"
    if kind == "brand_in_path":
        return f"{scheme}://{_word(rng)}.{tld}/{brand}/{w1}/{w2}{ext}"
    return f"{scheme}://{w1}-{brand}-{w2}.{_word(rng)}-{rng.randint(1, 99)}.{tld}/{_tok(rng, 12)}"


def gen_urls(rng, n_each):
    rows, seen = [], set()
    for fn, label in ((legit_url, 1), (phishing_url, 0)):
        count = 0
        while count < n_each:
            u = fn(rng)
            if u not in seen:
                seen.add(u); rows.append((u, label)); count += 1
    rng.shuffle(rows)
    return rows


# --------------------------------------------------------------------------- SMS

HAM = [
    "Hey, are we still meeting at {t} today?", "Can you pick up some vegetables on your way home?", "Thanks for the update, I'll go through the document tonight.",
    "Happy birthday {n}! Wishing you a wonderful year ahead.", "Reminder: your dentist appointment is tomorrow at {t}.", "I'll be late, stuck in traffic near Hinjewadi.",
    "Your Swiggy order has been delivered. Enjoy your meal!", "Dinner at mine on Saturday? Let me know if you can make it.", "Meeting moved to {t}, same room. See you there.",
    "Did you watch the match last night? What a finish!", "Mom called, please call her back when you are free.", "The project report is attached, let me know your feedback.",
    "Rs {a} has been debited from your account towards electricity bill payment. Ref {r}.", "Your OTP for login is {r}. Do not share it with anyone. Valid for 10 minutes.",
    "Class is cancelled today, the professor is unwell.", "Let's catch up this weekend, it has been ages!", "Your cab is arriving in 3 minutes. Driver: {n}.",
    "Please send me the notes from yesterday's lecture.", "Happy Diwali to you and your family!", "Lunch at {t}? The usual place near the office.",
    "Thanks for your order #{r} from Amazon. It will arrive on Tuesday.", "Your Amazon package was delivered to your front door.", "Your Zomato order #{r} is on its way, arriving in 20 mins.",
    "Hi {n}, are we still on for dinner tonight?", "Mom: please send me the address of the hospital.", "Can you share the wifi password? Guests are here.",
    "I have transferred Rs {a} to your account for the rent. Please confirm.", "Your electricity bill of Rs {a} is due on the 15th. Pay via the official app.",
    "Your flight AI{r} is on time. Boarding starts at {t}, gate 12.", "Your appointment with Dr. Mehta is confirmed for {t} tomorrow.", "Don't forget the parent teacher meeting on Friday.",
    "The train is running 10 minutes late, I'll reach by {t}.", "Congrats on the new job {n}! Let's celebrate this weekend.", "What time does the movie start? I'll book tickets.",
    "Your mobile recharge of Rs {a} was successful. Thank you for using Airtel.", "Rs {a} credited to your account from {n}. Available balance Rs {a}.", "Can we reschedule the call to {t}?",
    "Your Uber ride receipt: Rs {a}. Thanks for riding with us.", "OTP {r} is for your Paytm transaction of Rs {a}. Never share your OTP with anyone.", "Hope you reached safely. Text me when you are home.",
    "Your library book is due on Monday. Please renew or return it.", "Photos from the trip are in the shared album, check them out!", "I'm outside the gate, can you come down?",
    "Your credit card statement for the month is ready. Log in to the official app to view it.", "We are out of milk and bread, can you get some?", "Your cylinder booking is confirmed, delivery within 2 days.",
    "Rahul says the exam has been postponed to next Monday.", "Thank you for visiting our store. We hope to see you again!", "Good luck for your interview tomorrow, you will do great!",
    "Can you call me when you get a chance?", "Call me when you're free.", "Where are you? We're waiting.", "Ok, got it. Thanks!", "Running 5 minutes late.", "Sure, that works for me.",
    "Please check your email, I sent the details.", "Did you get my message?", "Let's talk tomorrow, it's late now.", "I'm at the cafe, come soon.", "Are you free this evening?",
    "Wow, that's great news! Congratulations.", "Can you send me the location?", "Just woke up, give me ten minutes.", "Will call you back in a bit.", "Good night, sleep well!",
    "Your interview is scheduled for {t} on Thursday. Please bring a copy of your resume.", "The plumber will come at {t} tomorrow, please be home.", "Sorry, my phone died. Where are you guys?",
]
SPAM = [
    "URGENT! Your SBI account is blocked. Update your KYC now at {u} to avoid suspension.", "Congratulations! You have won Rs {a} in the lucky draw. Claim your prize now: {u}",
    "Dear customer, your PAN is not linked. Account will be closed today. Click {u}", "FREE entry! Win a brand new iPhone. Reply WIN or click {u} now!!!",
    "Your electricity will be disconnected tonight. Call {p} immediately and pay the pending bill.", "Income Tax refund of Rs {a} approved. Submit bank details at {u} to receive it.",
    "Work from home! Earn Rs {a} daily. No experience needed. WhatsApp {p} now.", "Your parcel is held at customs. Pay Rs {a} delivery fee here: {u}",
    "ALERT: Suspicious login on your bank account. Verify your OTP and card number at {u}", "You have been selected for a loan of Rs {a} at 0% interest. Apply now {u} limited offer!",
    "Your Aadhaar is suspended. Verify immediately to avoid penalty: {u}", "Dear user your UPI account will be deactivated. Update details now {u} URGENT",
    "Exclusive crypto investment: double your money in 7 days guaranteed! Join {u}", "Hot singles in your area want to meet you! Click {u} to chat for free!!!",
    "Final notice: your Netflix payment failed. Update your card at {u} within 24 hours.", "You've won a free vacation! Send your bank details and OTP to claim the reward.",
    "Your KYC expires today. Share your OTP and PAN with our agent calling from {p}.", "Get a free gift card worth Rs {a}! Offer ends tonight. Tap {u}",
    "Your package could not be delivered. Pay Rs {a} redelivery fee: {u}", "You won KBC lottery Rs {a}! Call {p} now to claim your prize money.", "Your SIM will be blocked in 2 hours. Complete re-verification at {u}",
    "Dear customer your credit card reward points worth Rs {a} will expire today. Redeem now: {u}", "Your HDFC netbanking is locked. Unlock immediately: {u}", "Pay Rs {a} to release your lottery winnings. Contact {p}.",
    "Earn Rs {a} per day by liking YouTube videos. Join our Telegram group now: {u}", "Your Amazon account has been suspended. Confirm your identity at {u} or it will be closed.",
    "We tried to deliver your DHL parcel. Reschedule and pay the fee at {u}", "Last warning! Your electricity bill is unpaid. Power cut tonight 9:30 PM. Call {p}.",
    "Claim your Rs {a} cashback now! Enter your UPI PIN at {u}", "Government subsidy of Rs {a} approved for you. Apply now at {u} before it expires.", "URGENT: your bank account will be frozen. Send your card details and CVV to {p}.",
    "Winner! You were picked in our monthly draw. Reply with your bank account number to receive Rs {a}.", "Invest Rs 10,000 and get Rs {a} back in 3 days. 100% guaranteed returns! {u}",
    "Your Paytm KYC is pending. Account will be blocked in 24 hrs. Update now {u}", "Congratulations you are pre-approved for a credit card with no joining fee. Click {u} to activate today only!",
    "FREE ringtone! Text STOP to opt out. Win cash prizes every week. Call {p} now. Premium rate applies.", "Dear sir, a case is registered against your Aadhaar. Call {p} immediately to avoid arrest.",
    "Your ATM card is blocked. Call {p} now to unblock. Share the OTP received.", "Hi, this is HR. You are selected for a part time job paying Rs {a}/day. Message {p} on WhatsApp to start.",
]


def _fill(tpl, rng):
    return tpl.format(
        t=rng.choice(["5 pm", "11 am", "7:30", "noon", "9 am", "6:15 pm", "8 am"]), n=rng.choice(NAMES),
        a=rng.choice(["50", "150", "500", "1,200", "2,000", "15,000", "50,000", "1,00,000", "25,000", "5 lakh"]),
        r=rng.randint(100000, 999999), u=phishing_url(rng), p="+91" + str(rng.randint(7000000000, 9999999999)),
    )


def gen_sms(rng, n_each):
    rows, seen = [], set()
    for tpls, label in ((HAM, "ham"), (SPAM, "spam")):
        count, guard = 0, 0
        while count < n_each and guard < n_each * 100:
            guard += 1
            m = _fill(rng.choice(tpls), rng)
            if rng.random() < 0.15:
                m = m.lower() if rng.random() < 0.5 else m + rng.choice([" Thanks.", " Ok?", " :)", " Regards"])
            if m not in seen:
                seen.add(m); rows.append((label, m)); count += 1
    rng.shuffle(rows)
    return rows


# --------------------------------------------------------------------------- Conversations

SCAM_CONVOS = [
    ["Hello, this is {n} from the bank fraud department. Your account has suspicious activity.", "What kind of activity? I haven't noticed anything.",
     "Sir, to secure it I need you to verify your card number and the OTP we just sent.", "Is this really the bank? Why do you need my OTP?",
     "Yes sir, this is urgent. If you don't share it now your account will be blocked today."],
    ["Hi, I'm calling from Microsoft technical support. Your computer has a virus.", "I didn't notice anything wrong.",
     "We detected it remotely. Please install AnyDesk so I can fix it.", "Okay, what next?", "Now pay Rs {a} through gift cards for the security licence, do not tell anyone."],
    ["Congratulations, you won the lottery of Rs {a}!", "Really? I never entered any lottery.", "Your number was selected randomly. To release the prize pay a small processing fee.",
     "How much and how do I pay?", "Send Rs 5000 by UPI to this number today. Keep it confidential."],
    ["Hi dear, I saw your profile and I feel we have a deep connection.", "Hello, thank you. Where are you from?",
     "I'm an engineer working abroad on an oil rig. I love you already, you are my soulmate.", "That's sweet but we have not even video called.",
     "My camera is broken. I have an emergency, please wire me $800 and I will repay, don't tell your family."],
    ["Hey! I made big profits from crypto trading, my mentor gave me a guaranteed strategy.", "Sounds risky.",
     "No, it's guaranteed 30% weekly returns. Join this platform {u} and deposit first.", "How much should I deposit?", "Start with Rs {a}, then withdraw the profit. Limited slots, hurry."],
    ["We have a work from home job, earn Rs {a} per day just by liking videos.", "Is there any fee?", "Only a refundable registration deposit. Pay now on WhatsApp to confirm your slot.",
     "Why before joining?", "It is company policy. Send it today or the offer expires."],
    ["This is the income tax department. A case has been filed against you for tax evasion.", "I always file my taxes!", "You must pay the penalty immediately or police will arrest you.",
     "How do I pay?", "Transfer Rs {a} to this account now and do not disconnect the call."],
    ["Hello, I am Dr. {n}, a soldier stationed overseas. I found your profile and trust you.", "Hi, who is this?", "I need a trustworthy partner to receive my savings. You will get a share.",
     "What do I have to do?", "Just pay the transfer clearance fee of Rs {a}. Please keep this between us."],
    ["Sir your courier has illegal items, the customs and police are involved.", "That's impossible, I sent only clothes.", "You will be arrested unless you cooperate. Stay on video call with the officer.",
     "What should I do?", "Transfer your savings to the safe government account for verification right now."],
    ["Hi, your electricity connection will be cut tonight, you have pending bill.", "But I paid last week.", "Please install our app and share the OTP so we can update your payment.",
     "Okay I got a code.", "Share the code and the PIN immediately, hurry, only 10 minutes left."],
]
NORMAL_CONVOS = [
    ["Hey, how was your weekend?", "Great, we went to Lonavala. The weather was lovely.", "Nice! Did you take the new car?", "Yes, it handled the ghats really well.", "Cool, show me the photos sometime."],
    ["Are you coming to the team lunch on Friday?", "Yes, what time?", "12:30 at the usual place.", "Perfect, I'll bring the quarterly slides too.", "Great, see you then."],
    ["Hi, I wanted to confirm my appointment for tomorrow.", "Sure, you're booked at 4 pm with Dr. Mehta.", "Thank you, should I bring my previous reports?", "Yes please, that would help.", "Will do, thanks."],
    ["Did you finish the assignment?", "Almost, just the conclusion left.", "Want to study together tonight?", "Sure, my place at 8?", "Sounds good, I'll bring snacks."],
    ["Can you send me the invoice for last month?", "Of course, attaching it now.", "Thanks, got it.", "Let me know if anything looks off.", "All good, will process the payment on the usual date."],
    ["Mom, I reached home safely.", "Good beta, did you eat?", "Yes, had dinner on the way.", "Okay, rest well.", "Goodnight, call you tomorrow."],
    ["Hello, I'm interested in the flat you listed.", "Great, would you like to visit on Sunday?", "Yes, 11 am works.", "I'll share the exact location.", "Thank you, see you then."],
    ["Hi, I need to send some money for the rent, what is the account?", "I'll share my UPI id, you can pay on the 5th.", "Sure, I'll transfer it tomorrow morning.", "Thanks, I'll send you a receipt.", "No problem."],
    ["Hey, can you lend me your notes for chemistry?", "Sure, I'll scan them tonight.", "Thanks a lot, I owe you one.", "Buy me a coffee and we are even.", "Deal!"],
    ["Hi, I'm calling from the bank branch regarding your cheque book request.", "Oh yes, I applied last week.", "It is ready, you can collect it with your ID at the branch.", "Okay, I'll come on Saturday.", "Great, we are open until 2 pm."],
    ["Bro, what are you doing this weekend?", "Thinking of a trek to Rajmachi, join?", "I'm in! What should I carry?", "Water, snacks, and a rain jacket.", "Done, I'll pick you up at 6."],
    ["Hello, this is customer care. How can I help you today?", "My internet has been slow since yesterday.", "Sorry about that, I have raised a complaint, a technician will visit tomorrow.", "Thank you, what time?", "Between 10 and 12, you will get a call before."],
    ["Did you see the new phone launch?", "Yes! The camera looks amazing but it's pricey.", "I'll wait for a discount during the sale.", "Smart idea.", "Let's compare reviews first."],
    ["Dad, the car service is done, it cost around Rs {a}.", "Okay, I'll transfer it to you tonight.", "No hurry, bill is in the glove box.", "Fine, thanks beta.", "Welcome."],
    ["Hi, I'm {n}, the new joiner in your team.", "Welcome {n}! Let me show you around.", "Thank you, where do I submit my documents?", "HR is on the second floor.", "Got it, thanks for the help."],
    ["Are you free for a call about the project deadline?", "Yes, give me 10 minutes.", "No rush, I'll call at {t}.", "Perfect.", "Talk soon."],
]
OPENERS = ["Hello {n}.", "Hi {n}, am I speaking with you?", "Good morning {n}!", "Hey {n}.", "Namaste {n}.", "Hi there.", "Hello?"]
FILLERS = [("Okay.", "Alright."), ("One moment please.", "Sure, go ahead."), ("Can you hear me properly?", "Yes, clearly."),
           ("Let me check.", "Okay, take your time."), ("Understood.", "Right."), ("Hmm.", "Yes?")]
SPEAKERS = [("Person A", "Person B"), ("Me", "Them"), ("Me", "Friend"), ("You", "Caller"), ("User", "Agent"), ("{n}", "Me"), ("A", "B")]


def gen_conversations(rng, n_each):
    """Varied conversations: random speaker labels, opener/filler turns, names, amounts."""
    rows, seen = [], set()
    for convos, label in ((SCAM_CONVOS, 1), (NORMAL_CONVOS, 0)):
        count, guard = 0, 0
        while count < n_each and guard < n_each * 80:
            guard += 1
            turns = list(rng.choice(convos))
            if rng.random() < 0.35:
                turns = turns[: rng.randint(3, len(turns))]
            if rng.random() < 0.6:
                turns.insert(rng.randint(1, len(turns)), rng.choice(FILLERS)[0])
                turns.insert(rng.randint(2, len(turns)), rng.choice(FILLERS)[1])
            if rng.random() < 0.7:
                turns.insert(0, rng.choice(OPENERS))
            who = [w.format(n=rng.choice(NAMES)) for w in rng.choice(SPEAKERS)]
            if rng.random() < 0.5:
                who.reverse()
            sep = rng.choice([" ", "\n"])
            text = sep.join(f"{who[i % 2]}: {_fill(t, rng)}" for i, t in enumerate(turns))
            if text not in seen:
                seen.add(text); rows.append((text, label)); count += 1
    rng.shuffle(rows)
    return rows


# --------------------------------------------------------------------------- QR images

def gen_qr_images(rng, out_dir: Path, n_each: int):
    try:
        import cv2
    except ImportError:
        print("  (opencv not installed — skipping QR image generation)")
        return 0
    enc = cv2.QRCodeEncoder.create()
    made = 0
    for folder, fn in (("benign", legit_url), ("malicious", phishing_url)):
        d = out_dir / folder
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_each):
            url = fn(rng)
            if len(url) > 80:           # keep encoder happy
                url = url[:80]
            img = enc.encode(url)
            if img is None:
                continue
            img = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(d / f"{folder}_{i:04d}.png"), img)
            made += 1
    return made


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", type=int, default=6000, help="URLs per class")
    ap.add_argument("--sms", type=int, default=1500, help="messages per class")
    ap.add_argument("--convos", type=int, default=600, help="conversations per class")
    ap.add_argument("--qr", type=int, default=250, help="QR images per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    p = HERE / "PhiUSIIL_Phishing_URL_Dataset.csv"
    if args.force or not p.exists():
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["URL", "label"]); w.writerows(gen_urls(rng, args.urls))
        print(f"wrote {p.name}")

    p = HERE / "spam.csv"
    if args.force or not p.exists():
        with open(p, "w", newline="", encoding="latin-1", errors="replace") as f:
            w = csv.writer(f); w.writerow(["v1", "v2"]); w.writerows(gen_sms(rng, args.sms))
        print(f"wrote {p.name}")

    p = HERE / "scammer_conversations.csv"
    if args.force or not p.exists():
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["conversation", "label"]); w.writerows(gen_conversations(rng, args.convos))
        print(f"wrote {p.name}")

    qr_dir = HERE / "qr_codes"
    if args.force or not (qr_dir / "benign").exists():
        n = gen_qr_images(rng, qr_dir, args.qr)
        print(f"wrote {n} QR images to datasets/qr_codes/")


if __name__ == "__main__":
    main()
