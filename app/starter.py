
from uuid import uuid4
from .models import Survey, Question, AnswerOption

def get_starter_survey() -> Survey:
    q = []
    q.append(Question(
        id=str(uuid4()),
        text="In the past month, how often have you bought any lottery product?",
        qtype="single",
        construct_tag="behavior_frequency",
        variable="Q1_FREQ",
        variable_main="behavior",
        label="Lottery purchase frequency (past month)",
        options=[
            AnswerOption(code="A", label="Never", valence=-1.0),
            AnswerOption(code="B", label="Once", valence=-0.5),
            AnswerOption(code="C", label="2-3 times", valence=0.2),
            AnswerOption(code="D", label="Weekly or more", valence=0.8),
        ],
        min_value=1, max_value=4
    ))
    q.append(Question(
        id=str(uuid4()),
        text="Which channel do you usually use to buy lottery products?",
        qtype="single",
        construct_tag="channel_pref",
        variable="Q2_CHAN",
        variable_main="channel",
        label="Usual purchase channel",
        options=[
            AnswerOption(code="A", label="In-store"),
            AnswerOption(code="B", label="Official website"),
            AnswerOption(code="C", label="Official mobile app"),
            AnswerOption(code="D", label="Other online retailer"),
        ],
        randomize=True
    ))
    q.append(Question(
        id=str(uuid4()),
        text="Please rate your agreement: 'Brand X offers good value for money.'",
        qtype="single",
        construct_tag="value_for_money",
        variable="Q3_VFM",
        variable_main="attitudes",
        label="Value for money agreement",
        options=[
            AnswerOption(code="1", label="Strongly disagree", valence=-1.0),
            AnswerOption(code="2", label="Disagree", valence=-0.5),
            AnswerOption(code="3", label="Neutral", valence=0.0),
            AnswerOption(code="4", label="Agree", valence=0.5),
            AnswerOption(code="5", label="Strongly agree", valence=1.0),
        ],
        min_value=1, max_value=5
    ))
    q.append(Question(
        id=str(uuid4()),
        text="Which of the following would make you more likely to try a new instant game?",
        qtype="multi",
        construct_tag="innovation",
        variable="Q4_TRIG",
        variable_main="innovation",
        label="Triggers to try new instant game",
        options=[
            AnswerOption(code="A", label="Introductory discount", valence=0.5),
            AnswerOption(code="B", label="Bigger top prize", valence=0.7),
            AnswerOption(code="C", label="Eco-friendly positioning", valence=0.4),
            AnswerOption(code="D", label="Exclusive themes/brands", valence=0.3),
        ],
        max_choices=2, randomize=True
    ))
    q.append(Question(
        id=str(uuid4()),
        text="In one sentence, mention a recent headline involving lotteries in the last 7 days (UK).",
        qtype="open",
        construct_tag=None,
        variable="Q5_HEADLINE",
        variable_main="news",
        label="Recent lottery headline (UK)",
        needs_research=True
    ))
    q.append(Question(
        id=str(uuid4()),
        text="How likely are you to recommend Brand X to a friend?",
        qtype="single",
        construct_tag="brand_affinity",
        variable="Q6_NPS_INTENT",
        variable_main="advocacy",
        label="Recommendation likelihood",
        options=[
            AnswerOption(code="1", label="Very unlikely", valence=-1.0),
            AnswerOption(code="2", label="Unlikely", valence=-0.5),
            AnswerOption(code="3", label="Neutral", valence=0.0),
            AnswerOption(code="4", label="Likely", valence=0.5),
            AnswerOption(code="5", label="Very likely", valence=1.0),
        ],
        min_value=1, max_value=5
    ))
    return Survey(
        id=str(uuid4()),
        title="Lottery Purchase & Brand Perception v1",
        description="Starter survey covering behavior, channels, value perceptions, innovation triggers, a current-events probe, and recommendation intent.",
        questions=q,
    )
