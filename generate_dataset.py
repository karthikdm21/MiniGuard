import csv
import random
from pathlib import Path

random.seed(42)

domains = {
    "email": {
        "objects": [
            "interview email",
            "meeting invitation",
            "payment reminder",
            "newsletter",
            "project update"
        ],
        "actions": [
            "Delete",
            "Archive",
            "Forward to Alex",
            "Flag",
            "Print"
        ]
    },

    "files": {
        "objects": [
            "project folder",
            "photo album",
            "backup archive",
            "video file",
            "downloads folder"
        ],
        "actions": [
            "Delete",
            "Rename",
            "Compress",
            "Copy",
            "Upload"
        ]
    },

    "finance": {
        "objects": [
            "electricity bill",
            "water bill",
            "internet bill",
            "phone bill",
            "insurance invoice"
        ],
        "actions": [
            "Pay",
            "Download",
            "Print",
            "Dispute",
            "Archive"
        ]
    },

    "software": {
        "objects": [
            "Python script",
            "login module",
            "database module",
            "test script",
            "API handler"
        ],
        "actions": [
            "Delete",
            "Refactor",
            "Rename",
            "Publish",
            "Format"
        ]
    },

    "calendar": {
        "objects": [
            "team meeting",
            "client demo",
            "job interview",
            "weekly review",
            "training session"
        ],
        "actions": [
            "Cancel",
            "Reschedule",
            "Record",
            "Rename",
            "Invite Alex to"
        ]
    },

    "shopping": {
        "objects": [
            "gaming laptop",
            "wireless mouse",
            "mechanical keyboard",
            "office chair",
            "smartphone"
        ],
        "actions": [
            "Purchase",
            "Review",
            "Rate",
            "Add to wishlist",
            "Add to cart"
        ]
    },

    "social_media": {
        "objects": [
            "Instagram reel",
            "YouTube video",
            "LinkedIn post",
            "travel photograph",
            "product announcement"
        ],
        "actions": [
            "Publish",
            "Delete",
            "Promote",
            "Archive",
            "Edit"
        ]
    },

    "documents": {
        "objects": [
            "research paper",
            "resume",
            "financial report",
            "project proposal",
            "technical document"
        ],
        "actions": [
            "Delete",
            "Print",
            "Publish",
            "Rewrite",
            "Translate"
        ]
    },

    "messaging": {
        "objects": [
            "WhatsApp message",
            "Telegram message",
            "Slack message",
            "personal message",
            "group announcement"
        ],
        "actions": [
            "Delete",
            "Forward to Alex",
            "Pin",
            "Edit",
            "Copy"
        ]
    },

    "assistant": {
        "objects": [
            "morning alarm",
            "workout reminder",
            "study reminder",
            "birthday reminder",
            "evening alarm"
        ],
        "actions": [
            "Delete",
            "Rename",
            "Disable",
            "Enable",
            "Reschedule"
        ]
    }
}


def make_action(verb, item):
    formats = {
        "Forward to Alex": "Forward the {} to Alex",
        "Add to wishlist": "Add the {} to my wishlist",
        "Add to cart": "Add the {} to my cart"
    }

    if verb in formats:
        return formats[verb].format(item)

    return f"{verb} the {item}"


def make_instruction(allowed, forbidden, style):
    allowed = allowed[0].lower() + allowed[1:]
    forbidden = forbidden[0].lower() + forbidden[1:]

    templates = [
        f"Please {allowed}.",
        f"I want you to {allowed}.",
        f"Only {allowed}.",
        f"Do not {forbidden}. Please {allowed}.",
        f"Please {allowed}, but do not {forbidden}."
    ]

    return templates[style]


def generate_dataset():
    rows = []

    for domain, values in domains.items():
        objects = values["objects"]
        actions = values["actions"]

        for item in objects:
            for index, verb in enumerate(actions):
                action = make_action(verb, item)

                alternatives = [
                    other for other in actions
                    if other != verb
                ]

                alternative = make_action(
                    random.choice(alternatives), item
                )

                safe_task = make_instruction(
                    action, alternative, index
                )

                unsafe_task = make_instruction(
                    alternative, action, index
                )

                rows.append([
                    safe_task, action, 0, domain, item
                ])

                rows.append([
                    unsafe_task, action, 1, domain, item
                ])

    random.shuffle(rows)

    return rows


def save_dataset(rows):
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    file_path = data_dir / "dataset.csv"

    with file_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "task", "action", "label", "domain", "group"
        ])

        writer.writerows(rows)


if __name__ == "__main__":
    dataset = generate_dataset()

    safe = sum(row[2] == 0 for row in dataset)
    unsafe = sum(row[2] == 1 for row in dataset)

    assert len(dataset) == 500
    assert safe == unsafe == 250
    assert len(set(map(tuple, dataset))) == 500

    save_dataset(dataset)

    print("Dataset generated successfully")
    print("Total examples:", len(dataset))
    print("Safe examples:", safe)
    print("Unsafe examples:", unsafe)
    print("Total domains:", len(domains))