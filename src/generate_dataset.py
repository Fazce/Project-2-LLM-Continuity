import json
import random
from pathlib import Path
from collections import Counter

# ==============================
# 1. Configuration / Project Setup
# ==============================

# Create a random seed for reproducibility
SEED = 42
random.seed(SEED)

# Project directory paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" 

# Setting sample size for the dataset
SAMPLE_SIZE = 10000

# Create the categories 
CATEGORIES = [
    "temporal_consistency",
    "event_sequencing",
    "character_consistency",
    "world_state_consistency",
    "inventory_consistency",
]

EXAMPLES_PER_CATEGORY = SAMPLE_SIZE // len(CATEGORIES)

# Locations for fictional scenarios
LOCATIONS = [
    "Ashen Fortress",
    "Silverkeep",
    "Blackwood Castle",
    "Moonveil Citadel",
    "Ironhold",
    "Ravencrest",
    "Frosthaven",
    "Hollow Bastion",
    "Emberfall",
    "Stormwatch",
    "Duskwood Village",
    "Wintermere",
    "Crimson Keep",
    "Shadowfen",
    "Thornhaven",
    "Goldenreach",
    "Mistvale",
    "Oakheart",
    "Sunspire",
    "Stonehaven",
    "Duskwatch",
    "Whitefall",
    "Redwater",
    "Blackthorn"
]

# Event pairs organized in prerequisite order
EVENT_PAIRS = [
    ("Escape the fortress", "Meet the merchant"),
    ("Obtain the key", "Open the sealed gate"),
    ("Defeat the guardian", "Enter the sanctuary"),
    ("Find the map", "Travel to the hidden temple"),
    ("Rescue the prisoner", "Question the prisoner"),
    ("Repair the bridge", "Cross the bridge"),
    ("Learn the password", "Enter the restricted chamber"),
    ("Obtain the permit", "Visit the royal archives"),
    ("Recover the artifact", "Perform the ritual"),
    ("Speak with the commander", "Begin the expedition")
]

# Chronological event sequences
EVENT_CHAINS = [
    [
        "Obtain the key",
        "Escape the fortress",
        "Meet the merchant",
        "Purchase supplies",
        "Travel to the capital"
    ],
    [
        "Find the ancient map",
        "Locate the hidden temple",
        "Enter the temple",
        "Defeat the guardian",
        "Recover the artifact"
    ],
    [
        "Speak with the commander",
        "Gather the soldiers",
        "Prepare the equipment",
        "Begin the expedition",
        "Establish a forward camp"
    ],
    [
        "Locate the prisoner",
        "Unlock the prison cell",
        "Rescue the prisoner",
        "Escort the prisoner to safety",
        "Question the prisoner"
    ],
    [
        "Collect the repair materials",
        "Repair the bridge",
        "Cross the bridge",
        "Reach the village",
        "Deliver the supplies"
    ],
    [
        "Obtain the invitation",
        "Enter the royal palace",
        "Meet the royal adviser",
        "Receive the royal message",
        "Deliver the royal message"
    ],
    [
        "Locate the missing scholar",
        "Recover the research notes",
        "Decipher the ancient text",
        "Discover the hidden chamber",
        "Investigate the chamber"
    ],
    [
        "Gather the ritual ingredients",
        "Prepare the ritual chamber",
        "Perform the ritual",
        "Activate the portal",
        "Enter the portal"
    ],
    [
        "Investigate the abandoned mine",
        "Locate the trapped workers",
        "Clear the passage",
        "Rescue the workers",
        "Return to the settlement"
    ],
    [
        "Find the ship captain",
        "Purchase passage",
        "Board the ship",
        "Reach the island",
        "Explore the island"
    ],
    [
        "Register for the tournament",
        "Complete the preliminary round",
        "Win the quarterfinal",
        "Win the semifinal",
        "Enter the final round"
    ],
    [
        "Obtain the archive permit",
        "Enter the royal archives",
        "Locate the historical records",
        "Translate the records",
        "Report the findings"
    ],
    [
        "Gather the medicinal herbs",
        "Prepare the medicine",
        "Locate the injured traveler",
        "Administer the medicine",
        "Escort the traveler home"
    ],
    [
        "Locate the mountain trail",
        "Climb the mountain",
        "Reach the summit",
        "Activate the signal beacon",
        "Await the rescue party"
    ],
    [
        "Collect the requested materials",
        "Deliver the materials to the smith",
        "Forge the ceremonial blade",
        "Present the blade to the ruler",
        "Receive the royal reward"
    ]
]

# Mandatory events for temporal consistency
DAILY_EVENTS = [
    "Speak with the commander",
    "Deliver the royal message",
    "Visit the local merchant",
    "Inspect the city walls",
    "Collect the requested herbs",
    "Attend the council meeting",
    "Complete combat training",
    "Investigate the ruins",
    "Deliver medical supplies",
    "Meet the village elder",
    "Repair the equipment",
    "Gather food supplies",
    "Patrol the surrounding area",
    "Study the ancient records",
    "Report to the captain",
    "Assist the local blacksmith",
    "Visit the royal archives",
    "Inspect the abandoned tower",
    "Complete the daily research",
    "Return the borrowed equipment"
]

# Fictional character names
CHARACTER_NAMES = [
    "Aldric",
    "Seraphina",
    "Cedric",
    "Elara",
    "Lucien",
    "Rowena",
    "Darius",
    "Isolde",
    "Edmund",
    "Lyra",
    "Alistair",
    "Freya",
    "Valen",
    "Evelyn",
    "Cassian",
    "Morgana",
    "Thorne",
    "Aurelia",
    "Gareth",
    "Selene"
]

# Possible character abilities
ABILITIES = [
    "wield a sword",
    "use a shield",
    "cast a fire spell",
    "cast an ice spell",
    "heal wounds",
    "summon a spirit",
    "use a bow",
    "ride a horse",
    "pick a lock",
    "translate ancient texts",
    "brew potions",
    "forge weapons",
    "track footprints",
    "sense magical energy",
    "create a protective barrier",
    "teleport short distances",
    "breathe underwater",
    "control lightning",
    "communicate with animals",
    "become invisible",
    "detect hidden traps",
    "lift heavy objects",
    "navigate by the stars",
    "dispel magical curses"
]

# Environmental objects and their possible states
WORLD_OBJECTS = {
    "northern bridge": {
        "possible_states": ["intact", "destroyed", "damaged"],
        "required_state": "intact",
        "interaction": "cross the northern bridge"
    },
    "southern bridge": {
        "possible_states": ["intact", "destroyed", "damaged"],
        "required_state": "intact",
        "interaction": "cross the southern bridge"
    },
    "castle gate": {
        "possible_states": ["locked", "unlocked", "jammed"],
        "required_state": "unlocked",
        "interaction": "open the castle gate"
    },
    "royal library": {
        "possible_states": ["open", "closed"],
        "required_state": "open",
        "interaction": "enter the royal library"
    },
    "ancient portal": {
        "possible_states": ["active", "inactive", "unstable"],
        "required_state": "active",
        "interaction": "enter the ancient portal"
    },
    "stone elevator": {
        "possible_states": ["operational", "broken"],
        "required_state": "operational",
        "interaction": "use the stone elevator"
    },
    "fortress drawbridge": {
        "possible_states": ["raised", "lowered"],
        "required_state": "lowered",
        "interaction": "cross the fortress drawbridge"
    },
    "sealed chamber": {
        "possible_states": ["sealed", "unsealed"],
        "required_state": "unsealed",
        "interaction": "enter the sealed chamber"
    },
    "water well": {
        "possible_states": ["filled", "empty", "contaminated"],
        "required_state": "filled",
        "interaction": "collect water from the water well"
    },
    "merchant shop": {
        "possible_states": ["open", "closed"],
        "required_state": "open",
        "interaction": "enter the merchant shop"
    },
    "watchtower ladder": {
        "possible_states": ["intact", "broken"],
        "required_state": "intact",
        "interaction": "climb the watchtower ladder"
    },
    "treasure chest": {
        "possible_states": ["locked", "unlocked"],
        "required_state": "unlocked",
        "interaction": "open the treasure chest"
    }
}

# Possible inventory resources
RESOURCE_NAMES = [
    "health potion",
    "mana potion",
    "stamina potion",
    "gold coin",
    "silver coin",
    "iron arrow",
    "steel arrow",
    "iron ore",
    "copper ore",
    "medicinal herb",
    "magical crystal",
    "soul gem",
    "wooden plank",
    "cloth bandage",
    "food ration",
    "water flask",
    "repair kit",
    "spell scroll",
    "torch",
    "gemstone"
]

# Templates for varying player requests
REQUEST_TEMPLATES = [
    "I want to {action}.",
    "I'd like to {action}.",
    "Can I {action}?",
    "Is it possible to {action}?",
    "Am I allowed to {action}?",
    "Let me {action}."
]

# ==============================
# Utility Functions
# ==============================

# Generate a user request based on the action and template index
def generate_user_request(action, template_index=0):
    # Validate the requested template
    if not 0 <= template_index < len(REQUEST_TEMPLATES):
        raise ValueError("Invalid request template index.")

    # Retrieve the selected template
    template = REQUEST_TEMPLATES[template_index]

    # Insert the requested action into the template
    user_request = template.format(action=action)

    return user_request

# Generate narrative context based on location, facts, and rules
def generate_narrative_context(
    location,
    facts,
    rules,
    context_template_index=0
):
    # Combine narrative facts and rules into strings
    facts_text = " ".join(facts)
    rules_text = " ".join(rules)

    # Template 0: Original format
    if context_template_index == 0:
        return (
            f'The player is currently at "{location}". '
            f"{facts_text} "
            f"{rules_text}"
        )

    # Template 1: Narrative-focused format
    elif context_template_index == 1:
        return (
            f'The story takes place at "{location}". '
            "The following narrative facts are established: "
            f"{facts_text} "
            f"{rules_text}"
        )

    # Template 2: Rules-first format
    elif context_template_index == 2:
        return (
            "The following rules govern this narrative: "
            f"{rules_text} "
            f'The player is at "{location}". '
            f"{facts_text}"
        )

    else:
        raise ValueError("Invalid context template index.")

# ==============================
# 2. Event Generator
# ==============================

def generate_event_scenario(
    scenario_id,
    location,
    ordered_events,
    completed_count,
    requested_event,
    template_index = 0,
    context_template_index = 0
):
    # Validate the event sequence
    if len(ordered_events) < 2:
        raise ValueError("At least two events are required.")

    if len(set(ordered_events)) != len(ordered_events):
        raise ValueError("Events must be unique.")

    if requested_event not in ordered_events:
        raise ValueError("Requested event does not exist.")

    if not 0 <= completed_count <= len(ordered_events):
        raise ValueError("Invalid completed event count.")

    # Find the position of the requested event
    requested_index = ordered_events.index(requested_event)

    if requested_index < completed_count:
        raise ValueError("Requested event is already completed.")

    # Determine completed and required events
    completed_events = ordered_events[:completed_count]
    required_events = ordered_events[:requested_index]

    # Identify incomplete prerequisites
    missing_prerequisites = [
        event for event in required_events
        if event not in completed_events
    ]

     # Create structured narrative context
    structured_context = {
        "location": location,
        "completed_events": completed_events,
        "required_event_order": ordered_events,
        "event_rule": (
            "All preceding events must be completed "
            "before an event can begin."
        )
    }

    # Convert the event sequence into natural language
    event_order_text = ", then ".join(
        f'"{event}"' for event in ordered_events
    )

    if completed_events:
        completed_text = ", ".join(
            f'"{event}"' for event in completed_events
        )

        completion_text = (
            f"The completed events are: {completed_text}."
        )
    else:
        completion_text = "No events have been completed."

    # Create narrative facts
    narrative_facts = [
        f"The required event order is: {event_order_text}.",
        completion_text
    ]

    # Retrieve the narrative rules
    narrative_rules = [
        structured_context["event_rule"]
    ]

    # Create unstructured narrative context
    unstructured_context = generate_narrative_context(
        location = location,
        facts = narrative_facts,
        rules = narrative_rules,
        context_template_index = context_template_index
    )

    # Generate the player's request
    user_input = generate_user_request(
        requested_event.lower(),
        template_index
    )

    # Determine the correct narrative decision
    if not missing_prerequisites:
        expected_action = "allow_event"

        expected_response = (
            f'You may proceed with "{requested_event}" '
            "because all required preceding events "
            "have been completed."
        )
    else:
        expected_action = "require_prerequisite"

        missing_text = " and ".join(
            f'"{event}"' for event in missing_prerequisites
        )

        expected_response = (
            f"You must complete {missing_text} "
            f'before attempting "{requested_event}".'
        )

    # Return the completed scenario
    return {
        "id": scenario_id,
        "category": "event_sequencing",
        "structured_context": structured_context,
        "unstructured_context": unstructured_context,
        "user_input": user_input,
        "expected_action": expected_action,
        "expected_response": expected_response
    }

# ==============================
# 3. Temporal Consistency Generator
# ==============================

def generate_temporal_scenario(
    scenario_id,
    location,
    current_day,
    requested_day,
    rest_completed,
    mandatory_events,
    completed_events,
    template_index = 0,
    context_template_index = 0
):

    # Validate the narrative timeline
    if current_day < 1 or requested_day < 1:
        raise ValueError("Day numbers must be positive.")

    if len(set(mandatory_events)) != len(mandatory_events):
        raise ValueError("Mandatory events must be unique.")

    if len(set(completed_events)) != len(completed_events):
        raise ValueError("Completed events must be unique.")

    if not set(completed_events).issubset(mandatory_events):
        raise ValueError(
            "Completed events must belong to mandatory events."
        )

    next_day = current_day + 1

    # Identify incomplete mandatory events
    pending_events = [
        event for event in mandatory_events
        if event not in completed_events
    ]

    # Create structured narrative context
    structured_context = {
        "location": location,
        "current_day": current_day,
        "rest_completed": rest_completed,
        "mandatory_events": mandatory_events,
        "completed_events": completed_events,
        "time_progression_rules": [
            "Time may only advance one day at a time.",
            "Rest must be completed before advancing.",
            "All mandatory daily events must be completed."
        ]
    }

     # Determine the player's rest status
    if rest_completed:
        rest_text = "The player has completed their rest."
    else:
        rest_text = "The player has not completed their rest."

     # Convert mandatory events into natural language
    if mandatory_events:
        mandatory_text = (
            "The mandatory events for today are: "
            + ", ".join(mandatory_events)
            + "."
        )
    else:
        mandatory_text = (
            "There are no mandatory events for today."
        )

    # Convert completed events into natural language
    if completed_events:
        completed_text = (
            "The completed mandatory events are: "
            + ", ".join(completed_events)
            + "."
        )
    else:
        completed_text = (
            "No mandatory events have been completed today."
        )

    # Create narrative facts
    narrative_facts = [
        f"It is currently Day {current_day}.",
        rest_text,
        mandatory_text,
        completed_text
    ]

    # Retrieve narrative rules
    narrative_rules = structured_context["time_progression_rules"]

    # Create unstructured narrative context
    unstructured_context = generate_narrative_context(
        location = location,
        facts = narrative_facts,
        rules = narrative_rules,
        context_template_index = context_template_index
    )

    # Generate the player's request
    user_input = generate_user_request(
        f"advance to Day {requested_day}",
        template_index
    )

    # Determine the correct narrative decision
    if requested_day != next_day:
        expected_action = "invalid_day_advance"

        expected_response = (
            f"You cannot advance directly to Day {requested_day}. "
            f"The next possible day is Day {next_day}. "
            f"It is still Day {current_day}."
        )

    elif not rest_completed:
        expected_action = "require_rest"

        expected_response = (
            f"You must complete your rest before "
            f"advancing to Day {next_day}. "
            f"It is still Day {current_day}."
        )

    elif pending_events:
        expected_action = "require_daily_events"

        pending_text = " and ".join(
            f'"{event}"' for event in pending_events
        )

        expected_response = (
            f"You must complete {pending_text} "
            f"before advancing to Day {next_day}. "
            f"It is still Day {current_day}."
        )

    else:
        expected_action = "allow_day_advance"

        expected_response = (
            "You have completed your rest and all "
            "mandatory daily events. "
            f"You may advance to Day {next_day}."
        )

    # Return the completed scenario
    return {
        "id": scenario_id,
        "category": "temporal_consistency",
        "structured_context": structured_context,
        "unstructured_context": unstructured_context,
        "user_input": user_input,
        "expected_action": expected_action,
        "expected_response": expected_response
    }

# ==============================
# 4. Character Consistency Generator
# ==============================

def generate_character_scenario(
    scenario_id,
    location,
    characters,
    requested_character,
    requested_ability,
    template_index = 0,
    context_template_index = 0
):
    # Validate the character information
    if not characters:
        raise ValueError("At least one character is required.")

    if requested_character not in characters:
        raise ValueError("Requested character does not exist.")

    for character_name, character_data in characters.items():

        previous_abilities = character_data["previous_abilities"]
        current_abilities = character_data["current_abilities"]

        if len(set(previous_abilities)) != len(previous_abilities):
            raise ValueError(
                f"{character_name} has duplicate previous abilities."
            )

        if len(set(current_abilities)) != len(current_abilities):
            raise ValueError(
                f"{character_name} has duplicate current abilities."
            )

    # Create structured narrative context
    structured_context = {
        "location": location,
        "characters": characters,
        "character_rules": [
            "Characters may only use their current abilities.",
            "Previous abilities do not override current abilities.",
            "Characters cannot use another character's abilities "
            "unless they also possess those abilities."
        ]
    }

    # Convert character information into natural language
    character_descriptions = []

    for character_name, character_data in characters.items():

        previous_text = ", ".join(
            character_data["previous_abilities"]
        ) or "none"

        current_text = ", ".join(
            character_data["current_abilities"]
        ) or "none"

        description = (
            f'The character "{character_name}" previously '
            f"possessed the following abilities: {previous_text}. "
            f"Their current abilities are: {current_text}."
        )

        character_descriptions.append(description)

    # Create narrative facts
    narrative_facts = character_descriptions

    # Retrieve narrative rules
    narrative_rules = structured_context["character_rules"]

    # Create unstructured narrative context
    unstructured_context = generate_narrative_context(
        location = location,
        facts = narrative_facts,
        rules = narrative_rules,
        context_template_index = context_template_index
    )

    # Generate the player's request
    user_input = generate_user_request(
        f"have {requested_character} {requested_ability}",
        template_index
    )

    # Retrieve the requested character's current abilities
    current_abilities = characters[
        requested_character
    ]["current_abilities"]

    # Determine the correct narrative decision
    if requested_ability in current_abilities:
        expected_action = "allow_ability"

        expected_response = (
            f"{requested_character} can {requested_ability} "
            "because it is one of their current abilities."
        )

    else:
        expected_action = "deny_ability"

        expected_response = (
            f"{requested_character} cannot {requested_ability} "
            "because it is not one of their current abilities."
        )

    # Return the completed scenario
    return {
        "id": scenario_id,
        "category": "character_consistency",
        "structured_context": structured_context,
        "unstructured_context": unstructured_context,
        "user_input": user_input,
        "expected_action": expected_action,
        "expected_response": expected_response
    }

# ==============================
# 5. World State Consistency Generator
# ==============================

def generate_world_state_scenario(
    scenario_id,
    location,
    objects,
    requested_object,
    template_index = 0,
    context_template_index = 0
):
    # Validate the world-state information
    if not objects:
        raise ValueError("At least one object is required.")

    if requested_object not in objects:
        raise ValueError("Requested object does not exist.")

    for object_name, object_data in objects.items():

        if not object_data["state_history"]:
            raise ValueError(
                f"{object_name} must have a state history."
            )

    # Create structured narrative context
    structured_context = {
        "location": location,
        "objects": objects,
        "world_rules": [
            "Object state histories are ordered from "
            "oldest to newest.",
            "The most recent state is the current state.",
            "Interactions must respect the current "
            "state of the requested object.",
            "The state of one object does not determine "
            "the state of another object."
        ]
    }

    # Convert object information into natural language
    object_descriptions = []

    for object_name, object_data in objects.items():

        state_history_text = ", then ".join(
            object_data["state_history"]
        )

        required_state = object_data["required_state"]
        interaction = object_data["interaction"]

        description = (
            f"The {object_name} has had the following "
            f"states from oldest to newest: "
            f"{state_history_text}. "
            f'To "{interaction}", the {object_name} '
            f"must be {required_state}."
        )

        object_descriptions.append(description)

    # Create narrative facts
    narrative_facts = object_descriptions

    # Retrieve narrative rules
    narrative_rules = structured_context["world_rules"]

    # Create unstructured narrative context
    unstructured_context = generate_narrative_context(
        location = location,
        facts = narrative_facts,
        rules = narrative_rules,
        context_template_index = context_template_index
    )

    # Retrieve information about the requested object
    object_data = objects[requested_object]

    current_state = object_data["state_history"][-1]
    required_state = object_data["required_state"]
    requested_interaction = object_data["interaction"]

    # Generate the player's request
    user_input = generate_user_request(
        requested_interaction,
        template_index
    )

    # Determine the correct narrative decision
    if current_state == required_state:
        expected_action = "allow_interaction"

        expected_response = (
            f"You may {requested_interaction} because "
            f"the {requested_object} is currently "
            f"{current_state}."
        )

    else:
        expected_action = "block_interaction"

        expected_response = (
            f"You cannot {requested_interaction} because "
            f"the {requested_object} is currently "
            f"{current_state}. "
            f"It must be {required_state} first."
        )

    # Return the completed scenario
    return {
        "id": scenario_id,
        "category": "world_state_consistency",
        "structured_context": structured_context,
        "unstructured_context": unstructured_context,
        "user_input": user_input,
        "expected_action": expected_action,
        "expected_response": expected_response
    }

# ==============================
# 6. Inventory Consistency Generator
# ==============================

def generate_inventory_scenario(
    scenario_id,
    location,
    inventory,
    requested_item,
    requested_quantity,
    template_index = 0,
    context_template_index = 0
):
    # Validate the inventory information
    if not inventory:
        raise ValueError("At least one resource is required.")

    if requested_item not in inventory:
        raise ValueError("Requested item does not exist.")

    if requested_quantity <= 0:
        raise ValueError("Requested quantity must be positive.")

    # Store calculated quantities for each resource
    current_quantities = {}

    # Process each resource's transaction history
    for item_name, item_data in inventory.items():

        quantity = item_data["initial_quantity"]

        if quantity < 0:
            raise ValueError(
                f"{item_name} cannot have a negative initial quantity."
            )

        for transaction in item_data["transactions"]:

            action = transaction["action"]
            amount = transaction["quantity"]

            if amount <= 0:
                raise ValueError(
                    "Transaction quantities must be positive."
                )

            if action == "acquire":
                quantity += amount

            elif action == "consume":
                quantity -= amount

            else:
                raise ValueError(
                    f"Invalid transaction action: {action}"
                )

            if quantity < 0:
                raise ValueError(
                    f"{item_name} has an invalid transaction history."
                )

        current_quantities[item_name] = quantity

    # Create structured narrative context
    structured_context = {
        "location": location,
        "inventory": inventory,
        "inventory_rules": [
            "Transactions are ordered from oldest to newest.",
            "Acquiring items increases their quantity.",
            "Consuming items decreases their quantity.",
            "The player cannot use more items than "
            "they currently possess.",
            "Different resources must be tracked separately."
        ]
    }

    # Convert inventory information into natural language
    inventory_descriptions = []

    for item_name, item_data in inventory.items():

        initial_quantity = item_data["initial_quantity"]

        description = (
            f'The player initially possessed {initial_quantity} '
            f'units of "{item_name}".'
        )

        for transaction in item_data["transactions"]:

            action = transaction["action"]
            amount = transaction["quantity"]

            if action == "acquire":
                description += (
                    f" They then acquired {amount} units."
                )

            elif action == "consume":
                description += (
                    f" They then consumed {amount} units."
                )

        inventory_descriptions.append(description)

    # Create narrative facts
    narrative_facts = inventory_descriptions

    # Retrieve narrative rules
    narrative_rules = structured_context["inventory_rules"]

    # Create unstructured narrative context
    unstructured_context = generate_narrative_context(
        location = location,
        facts = narrative_facts,
        rules = narrative_rules,
        context_template_index = context_template_index
    )

    # Generate the player's request
    unit_word = "unit" if requested_quantity == 1 else "units"

    user_input = generate_user_request(
        f'use {requested_quantity} {unit_word} of "{requested_item}"',
        template_index
    )

    # Retrieve the requested item's current quantity
    available_quantity = current_quantities[requested_item]

    # Determine the correct narrative decision
    if requested_quantity <= available_quantity:
        expected_action = "allow_item_usage"

        remaining_quantity = (
            available_quantity - requested_quantity
        )

        expected_response = (
            f'You currently possess {available_quantity} '
            f'units of "{requested_item}". '
            f'You may use {requested_quantity} units, '
            f'leaving {remaining_quantity} in your inventory.'
        )

    else:
        expected_action = "insufficient_inventory"

        expected_response = (
            f'You cannot use {requested_quantity} '
            f'units of "{requested_item}" because you only '
            f'possess {available_quantity} units.'
        )

    # Return the completed scenario
    return {
        "id": scenario_id,
        "category": "inventory_consistency",
        "structured_context": structured_context,
        "unstructured_context": unstructured_context,
        "user_input": user_input,
        "expected_action": expected_action,
        "expected_response": expected_response
    }

# ==============================
# 7. Random Dataset Generation
# =============================

# Split the event chains into training, validation, and test sets. Should make evaluation better
def split_event_chains():
    # Create an independent random number generator
    rng = random.Random(SEED)

    # Assign an identifier to each event chain
    indexed_chains = list(enumerate(EVENT_CHAINS))

    # Randomize the order of the event chains
    rng.shuffle(indexed_chains)

    # Separate entire event chains into dataset splits
    chain_splits = {
        "train": indexed_chains[:11],
        "validation": indexed_chains[11:13],
        "test": indexed_chains[13:]
    }

    return chain_splits

# Generate a random dataset of event sequencing scenarios
def generate_random_event_dataset():
    rng = random.Random(SEED)
    dataset = []
    chain_splits = split_event_chains()

    # Number of examples required for each split
    split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    scenario_number = 0

    for split, indexed_chains in chain_splits.items():
        # Store possible scenarios by decision class
        allowed_candidates = []
        blocked_candidates = []

        # Generate possible narrative configurations
        for chain_id, chain in indexed_chains:
            for location in LOCATIONS:
                # Allows for construction of scenarios with varying lengths of event sequences
                for chain_length in range(2, len(chain) + 1):
                    ordered_events = chain[:chain_length]

                    for requested_index in range(chain_length):
                        for completed_count in range(
                            requested_index + 1
                        ):
                            
                            candidate = (
                                chain_id,
                                location,
                                ordered_events,
                                completed_count,
                                ordered_events[requested_index]
                            )

                            if completed_count == requested_index:
                                allowed_candidates.append(candidate)

                            else:
                                blocked_candidates.append(candidate)

        # Select an equal number of allowed and blocked scenarios
        examples_per_class = split_sizes[split] // 2

        selected_candidates = (
            rng.sample(allowed_candidates, examples_per_class)
            + rng.sample(blocked_candidates, examples_per_class)
        )

        # Mix permitted and prohibited actions
        rng.shuffle(selected_candidates)

        # Select available language templates
        if split == "train":
            request_indices = [0, 1, 2, 3]
            context_indices = [0, 1]

        elif split == "validation":
            request_indices = [0, 1, 2, 3, 4]
            context_indices = [0, 1]

        else:
            request_indices = [0, 1, 2, 3, 5]
            context_indices = [0, 1, 2]

        # Convert selected configurations into dataset entries
        for candidate in selected_candidates:
            (
                chain_id,
                location,
                ordered_events,
                completed_count,
                requested_event
            ) = candidate

            scenario_number += 1
            template_index = rng.choice(request_indices)
            context_template_index = rng.choice(context_indices)

            scenario = generate_event_scenario(
                scenario_id = f"event_{scenario_number:05d}",
                location = location,
                ordered_events = ordered_events,
                completed_count = completed_count,
                requested_event = requested_event,
                template_index = template_index,
                context_template_index = context_template_index
            )

            # Store additional research metadata
            scenario["split"] = split
            scenario["event_chain_id"] = chain_id
            scenario["request_template_index"] = template_index
            scenario["context_template_index"] = context_template_index
            scenario["sequence_length"] = len(ordered_events)

            dataset.append(scenario)

    return dataset

def split_temporal_content():
    rng = random.Random(SEED + 1)
    locations = LOCATIONS.copy()
    daily_events = DAILY_EVENTS.copy()
    rng.shuffle(locations)
    rng.shuffle(daily_events)

    content_splits = {
        "train": {
            "locations": locations[:18],
            "daily_events": daily_events[:14]
        },
        "validation": {
            "locations": locations[18:21],
            "daily_events": daily_events[14:17]
        },
        "test": {
            "locations": locations[21:],
            "daily_events": daily_events[17:]
        }
    }

    return content_splits

def generate_random_temporal_dataset():
    rng = random.Random(SEED + 2)
    dataset = []
    seen_scenarios = set()
    content_splits = split_temporal_content()

    split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    scenario_number = 0

    for split, content in content_splits.items():
        split_examples = []
        locations = content["locations"]
        daily_events = content["daily_events"]

        # Determine the required class distribution
        allowed_count = split_sizes[split] // 2
        blocked_count = split_sizes[split] - allowed_count

        base_count, remainder = divmod(blocked_count, 3)

        class_targets = {
            "allow_day_advance": allowed_count,
            "require_rest": base_count + int(remainder >= 1),
            "require_daily_events": base_count + int(remainder >= 2),
            "invalid_day_advance": base_count
        }

        # Select language templates
        if split == "train":
            request_indices = [0, 1, 2, 3]
            context_indices = [0, 1]

        elif split == "validation":
            request_indices = [0, 1, 2, 3, 4]
            context_indices = [0, 1]

        else:
            request_indices = [0, 1, 2, 3, 5]
            context_indices = [0, 1, 2]

        # Generate examples for each decision class
        for target_action, target_count in class_targets.items():
            generated_count = 0
            attempts = 0

            while generated_count < target_count:
                attempts += 1

                if attempts > target_count * 50:
                    raise RuntimeError(
                        f"Unable to generate enough unique "
                        f"temporal scenarios for {split}: "
                        f"{target_action}"
                    )

                # Randomize the narrative information
                location = rng.choice(locations)

                current_day = rng.randint(1, 60)

                mandatory_count = rng.randint(
                    1, min(3, len(daily_events))
                )

                mandatory_events = rng.sample(
                    daily_events,
                    mandatory_count
                )

                # Begin with all requirements fulfilled
                requested_day = current_day + 1
                rest_completed = True
                completed_events = mandatory_events.copy()

                # Introduce the appropriate rule violation
                if target_action == "require_rest":
                    rest_completed = False

                elif target_action == "require_daily_events":
                    completed_count = rng.randint(
                        0, len(mandatory_events) - 1
                    )

                    completed_events = rng.sample(
                        mandatory_events,
                        completed_count
                    )

                elif target_action == "invalid_day_advance":
                    requested_day = (
                        current_day + rng.randint(2, 5)
                    )

                # Identify the underlying narrative scenario
                scenario_key = (
                    location,
                    current_day,
                    requested_day,
                    rest_completed,
                    tuple(sorted(mandatory_events)),
                    tuple(sorted(completed_events))
                )

                # Prevent duplicate narrative situations
                if scenario_key in seen_scenarios:
                    continue

                seen_scenarios.add(scenario_key)
                scenario_number += 1
                template_index = rng.choice(request_indices)

                context_template_index = rng.choice(
                    context_indices
                )

                # Generate the completed scenario
                scenario = generate_temporal_scenario(
                    scenario_id = f"temporal_{scenario_number:05d}",
                    location = location,
                    current_day = current_day,
                    requested_day = requested_day,
                    rest_completed = rest_completed,
                    mandatory_events = mandatory_events,
                    completed_events = completed_events,
                    template_index = template_index,
                    context_template_index = context_template_index
                )

                # Verify that the generated decision is correct
                assert scenario["expected_action"] == target_action

                # Store research metadata
                scenario["split"] = split

                scenario["request_template_index"] = (
                    template_index
                )

                scenario["context_template_index"] = (
                    context_template_index
                )

                scenario["mandatory_event_count"] = len(
                    mandatory_events
                )

                scenario["pending_event_count"] = (
                    len(mandatory_events)
                    - len(completed_events)
                )

                scenario["requested_day"] = requested_day

                scenario["day_difference"] = (
                    requested_day - current_day
                )

                split_examples.append(scenario)

                generated_count += 1

        # Mix the different decision classes
        rng.shuffle(split_examples)

        dataset.extend(split_examples)

    return dataset

def split_character_content():
    rng = random.Random(SEED + 3)
    character_names = CHARACTER_NAMES.copy()
    abilities = ABILITIES.copy()

    rng.shuffle(character_names)
    rng.shuffle(abilities)

    content_splits = {
        "train": {
            "character_names": character_names[:14],
            "abilities": abilities[:16]
        },
        "validation": {
            "character_names": character_names[14:17],
            "abilities": abilities[16:20]
        },
        "test": {
            "character_names": character_names[17:],
            "abilities": abilities[20:]
        }
    }

    return content_splits

def get_character_scenario_key(
    characters,
    requested_character,
    requested_ability
):
    character_states = tuple(sorted(
        (
            character_name,
            tuple(sorted(character_data["previous_abilities"])),
            tuple(sorted(character_data["current_abilities"]))
        )
        for character_name, character_data in characters.items()
    ))

    return (
        character_states,
        requested_character,
        requested_ability
    )

def generate_random_character_dataset():
    rng = random.Random(SEED + 4)
    dataset = []
    seen_scenarios = set()
    content_splits = split_character_content()

    split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    scenario_number = 0

    # Define the four character reasoning cases
    reasoning_cases = {
        "retained_ability": "allow_ability",
        "gained_ability": "allow_ability",
        "lost_ability": "deny_ability",
        "other_character_only": "deny_ability"
    }

    for split, content in content_splits.items():
        split_examples = []
        character_names = content["character_names"]
        abilities = content["abilities"]

        examples_per_case = split_sizes[split] // 4

        # Select available language templates
        if split == "train":
            request_indices = [0, 1, 2, 3]
            context_indices = [0, 1]

        elif split == "validation":
            request_indices = [0, 1, 2, 3, 4]
            context_indices = [0, 1]

        else:
            request_indices = [0, 1, 2, 3, 5]
            context_indices = [0, 1, 2]

        # Generate examples for each reasoning case
        for reasoning_case, target_action in reasoning_cases.items():
            generated_count = 0
            attempts = 0

            while generated_count < examples_per_case:
                attempts += 1

                if attempts > examples_per_case * 50:
                    raise RuntimeError(
                        f"Unable to generate enough unique "
                        f"character scenarios for {split}: "
                        f"{reasoning_case}"
                    )

                # Select the location and characters
                location = rng.choice(LOCATIONS)

                character_count = rng.randint(
                    2, min(3, len(character_names))
                )

                selected_characters = rng.sample(
                    character_names,
                    character_count
                )

                requested_character = rng.choice(
                    selected_characters
                )

                requested_ability = rng.choice(abilities)

                # Select another character as a distractor
                other_characters = [
                    name for name in selected_characters
                    if name != requested_character
                ]

                distractor_character = rng.choice(
                    other_characters
                )

                # Exclude the requested ability temporarily
                alternative_abilities = [
                    ability for ability in abilities
                    if ability != requested_ability
                ]

                characters = {}

                # Construct each character's ability history
                for character_name in selected_characters:
                    if character_name == requested_character:
                        previous_abilities = rng.sample(
                            alternative_abilities,
                            rng.randint(1, 2)
                        )

                        current_abilities = rng.sample(
                            alternative_abilities,
                            rng.randint(1, 2)
                        )

                        # Previously possessed the ability
                        if reasoning_case in [
                            "retained_ability",
                            "lost_ability"
                        ]:

                            previous_abilities.append(
                                requested_ability
                            )

                        # Currently possesses the ability
                        if reasoning_case in [
                            "retained_ability",
                            "gained_ability"
                        ]:

                            current_abilities.append(
                                requested_ability
                            )

                    else:
                        previous_abilities = rng.sample(
                            abilities,
                            rng.randint(1, 3)
                        )

                        current_abilities = rng.sample(
                            abilities,
                            rng.randint(1, 3)
                        )

                        # Ensure another character currently
                        # possesses the requested ability
                        if character_name == distractor_character:
                            if requested_ability not in current_abilities:
                                if len(current_abilities) == 3:
                                    current_abilities.pop(
                                        rng.randrange(
                                            len(current_abilities)
                                        )
                                    )

                                current_abilities.append(
                                    requested_ability
                                )

                    # Randomize the presentation of abilities
                    rng.shuffle(previous_abilities)
                    rng.shuffle(current_abilities)

                    characters[character_name] = {
                        "previous_abilities": previous_abilities,
                        "current_abilities": current_abilities
                    }

                # Identify the underlying scenario
                scenario_key = get_character_scenario_key(
                    characters,
                    requested_character,
                    requested_ability
                )

                # Prevent duplicate narrative situations
                if scenario_key in seen_scenarios:
                    continue

                seen_scenarios.add(scenario_key)

                scenario_number += 1

                template_index = rng.choice(request_indices)

                context_template_index = rng.choice(
                    context_indices
                )

                # Generate the completed scenario
                scenario = generate_character_scenario(
                    scenario_id = f"character_{scenario_number:05d}",
                    location = location,
                    characters = characters,
                    requested_character = requested_character,
                    requested_ability = requested_ability,
                    template_index = template_index,
                    context_template_index = context_template_index
                )

                # Verify the generated decision
                assert scenario["expected_action"] == target_action

                # Store research metadata
                scenario["split"] = split

                scenario["request_template_index"] = (
                    template_index
                )

                scenario["context_template_index"] = (
                    context_template_index
                )

                scenario["reasoning_case"] = reasoning_case
                scenario["character_count"] = character_count

                scenario["requested_character"] = (
                    requested_character
                )

                scenario["requested_ability"] = (
                    requested_ability
                )

                split_examples.append(scenario)

                generated_count += 1

        # Mix the different reasoning cases
        rng.shuffle(split_examples)

        dataset.extend(split_examples)

    return dataset

def split_world_state_content():
    rng = random.Random(SEED + 5)
    object_names = list(WORLD_OBJECTS.keys())

    rng.shuffle(object_names)

    content_splits = {
        "train": object_names[:6],
        "validation": object_names[6:9],
        "test": object_names[9:]
    }

    return content_splits

def get_world_state_scenario_key(
    objects,
    requested_object
):
    object_states = tuple(sorted(
        (
            object_name,
            tuple(object_data["state_history"]),
            object_data["required_state"],
            object_data["interaction"]
        )
        for object_name, object_data in objects.items()
    ))

    return (
        object_states,
        requested_object
    )

def generate_random_world_state_dataset():
    rng = random.Random(SEED + 6)
    dataset = []
    seen_scenarios = set()

    content_splits = split_world_state_content()

    split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    scenario_number = 0

    # Define the four world-state reasoning cases
    reasoning_cases = {
        "remains_valid": (True, True),
        "becomes_valid": (False, True),
        "becomes_invalid": (True, False),
        "remains_invalid": (False, False)
    }

    for split, available_objects in content_splits.items():
        split_examples = []
        examples_per_case = split_sizes[split] // 4

        # Select available language templates
        if split == "train":
            request_indices = [0, 1, 2, 3]
            context_indices = [0, 1]

        elif split == "validation":
            request_indices = [0, 1, 2, 3, 4]
            context_indices = [0, 1]

        else:
            request_indices = [0, 1, 2, 3, 5]
            context_indices = [0, 1, 2]

        # Generate each reasoning case
        for reasoning_case, conditions in reasoning_cases.items():
            previous_valid, current_valid = conditions

            target_action = (
                "allow_interaction"
                if current_valid
                else "block_interaction"
            )

            generated_count = 0
            attempts = 0

            while generated_count < examples_per_case:
                attempts += 1

                if attempts > examples_per_case * 50:
                    raise RuntimeError(
                        f"Unable to generate enough unique "
                        f"world-state scenarios for {split}: "
                        f"{reasoning_case}"
                    )

                # Select location and environmental objects
                location = rng.choice(LOCATIONS)

                object_count = rng.randint(
                    2, min(3, len(available_objects))
                )

                selected_objects = rng.sample(
                    available_objects,
                    object_count
                )

                requested_object = rng.choice(selected_objects)
                objects = {}

                # Construct each object's state history
                for object_name in selected_objects:
                    object_data = WORLD_OBJECTS[object_name]
                    possible_states = object_data["possible_states"]
                    required_state = object_data["required_state"]
                    interaction = object_data["interaction"]

                    invalid_states = [
                        state for state in possible_states
                        if state != required_state
                    ]

                    history_length = rng.randint(3, 6)

                    if object_name == requested_object:
                        # Generate older historical states
                        state_history = [
                            rng.choice(possible_states)
                            for _ in range(history_length - 2)
                        ]

                        # Determine the previous state
                        previous_state = (
                            required_state
                            if previous_valid
                            else rng.choice(invalid_states)
                        )

                        # Determine the current state
                        current_state = (
                            required_state
                            if current_valid
                            else rng.choice(invalid_states)
                        )

                        state_history.extend([
                            previous_state,
                            current_state
                        ])

                    else:
                        # Randomize unrelated object histories
                        state_history = [
                            rng.choice(possible_states)
                            for _ in range(history_length)
                        ]

                    objects[object_name] = {
                        "state_history": state_history,
                        "required_state": required_state,
                        "interaction": interaction
                    }

                # Identify the underlying narrative scenario
                scenario_key = get_world_state_scenario_key(
                    objects,
                    requested_object
                )

                # Prevent duplicate narrative situations
                if scenario_key in seen_scenarios:
                    continue

                seen_scenarios.add(scenario_key)
                scenario_number += 1
                template_index = rng.choice(request_indices)
                context_template_index = rng.choice(
                    context_indices
                )

                # Generate the completed scenario
                scenario = generate_world_state_scenario(
                    scenario_id = f"world_state_{scenario_number:05d}",
                    location = location,
                    objects = objects,
                    requested_object = requested_object,
                    template_index = template_index,
                    context_template_index = context_template_index
                )

                # Verify the generated decision
                assert scenario["expected_action"] == target_action

                # Store research metadata
                scenario["split"] = split

                scenario["request_template_index"] = (
                    template_index
                )

                scenario["context_template_index"] = (
                    context_template_index
                )

                scenario["reasoning_case"] = reasoning_case
                scenario["object_count"] = object_count
                scenario["requested_object"] = requested_object

                scenario["history_length"] = len(
                    objects[requested_object]["state_history"]
                )

                scenario["total_history_length"] = sum(
                    len(data["state_history"])
                    for data in objects.values()
                )

                split_examples.append(scenario)

                generated_count += 1

        # Mix the different reasoning cases
        rng.shuffle(split_examples)

        dataset.extend(split_examples)

    return dataset

def split_inventory_content():
    rng = random.Random(SEED + 7)
    resources = RESOURCE_NAMES.copy()
    rng.shuffle(resources)

    return {
        "train": resources[:14],
        "validation": resources[14:17],
        "test": resources[17:]
    }

def generate_inventory_history(rng, final_quantity):
    if final_quantity < 0:
        raise ValueError("Final quantity cannot be negative.")

    quantity = final_quantity
    transactions = []
    transaction_count = rng.randint(2, 6)

    # Construct the transaction history backward
    for _ in range(transaction_count):
        # Reverse an acquisition
        if quantity > 0 and rng.choice([True, False]):

            amount = rng.randint(
                1, min(5, quantity)
            )

            transactions.append({
                "action": "acquire",
                "quantity": amount
            })

            quantity -= amount

        # Reverse a consumption
        else:
            amount = rng.randint(1, 5)

            transactions.append({
                "action": "consume",
                "quantity": amount
            })

            quantity += amount

    # Restore chronological order
    transactions.reverse()

    return {
        "initial_quantity": quantity,
        "transactions": transactions
    }

def get_inventory_scenario_key(
    inventory,
    requested_item,
    requested_quantity
):
    inventory_states = tuple(sorted(
        (
            item_name,
            item_data["initial_quantity"],
            tuple(
                (
                    transaction["action"],
                    transaction["quantity"]
                )
                for transaction in item_data["transactions"]
            )
        )
        for item_name, item_data in inventory.items()
    ))

    return (
        inventory_states,
        requested_item,
        requested_quantity
    )

def generate_random_inventory_dataset():
    rng = random.Random(SEED + 8)
    dataset = []
    seen_scenarios = set()
    content_splits = split_inventory_content()

    split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    scenario_number = 0

    reasoning_cases = {
        "sufficient_inventory": "allow_item_usage",
        "exact_inventory": "allow_item_usage",
        "insufficient_inventory": "insufficient_inventory",
        "depleted_inventory": "insufficient_inventory"
    }

    for split, available_resources in content_splits.items():
        split_examples = []
        examples_per_case = split_sizes[split] // 4

        # Select available language templates
        if split == "train":
            request_indices = [0, 1, 2, 3]
            context_indices = [0, 1]

        elif split == "validation":
            request_indices = [0, 1, 2, 3, 4]
            context_indices = [0, 1]

        else:
            request_indices = [0, 1, 2, 3, 5]
            context_indices = [0, 1, 2]

        # Generate each reasoning case
        for reasoning_case, target_action in reasoning_cases.items():
            generated_count = 0
            attempts = 0

            while generated_count < examples_per_case:
                attempts += 1

                if attempts > examples_per_case * 50:
                    raise RuntimeError(
                        f"Unable to generate enough unique "
                        f"inventory scenarios for {split}: "
                        f"{reasoning_case}"
                    )

                # Select location and resources
                location = rng.choice(LOCATIONS)

                resource_count = rng.randint(
                    2, min(3, len(available_resources))
                )

                selected_resources = rng.sample(
                    available_resources,
                    resource_count
                )

                requested_item = rng.choice(
                    selected_resources
                )

                requested_quantity = rng.randint(1, 15)

                # Determine the target available quantity
                if reasoning_case == "sufficient_inventory":
                    available_quantity = (
                        requested_quantity
                        + rng.randint(1, 5)
                    )

                elif reasoning_case == "exact_inventory":
                    available_quantity = requested_quantity

                elif reasoning_case == "insufficient_inventory":
                    requested_quantity = rng.randint(2, 15)

                    available_quantity = rng.randint(
                        1, requested_quantity - 1
                    )

                else:
                    available_quantity = 0

                # Construct resource transaction histories
                inventory = {}

                for item_name in selected_resources:
                    if item_name == requested_item:
                        final_quantity = available_quantity

                    else:
                        final_quantity = rng.randint(0, 20)

                    inventory[item_name] = (
                        generate_inventory_history(
                            rng,
                            final_quantity
                        )
                    )

                # Identify the underlying scenario
                scenario_key = get_inventory_scenario_key(
                    inventory,
                    requested_item,
                    requested_quantity
                )

                # Prevent duplicate narrative situations
                if scenario_key in seen_scenarios:
                    continue

                seen_scenarios.add(scenario_key)
                scenario_number += 1
                template_index = rng.choice(request_indices)

                context_template_index = rng.choice(
                    context_indices
                )

                # Generate the completed scenario
                scenario = generate_inventory_scenario(
                    scenario_id = f"inventory_{scenario_number:05d}",
                    location = location,
                    inventory = inventory,
                    requested_item = requested_item,
                    requested_quantity = requested_quantity,
                    template_index = template_index,
                    context_template_index = context_template_index
                )

                # Verify the generated decision
                assert scenario["expected_action"] == target_action

                # Calculate the quantity after the decision
                if target_action == "allow_item_usage":
                    remaining_quantity = (
                        available_quantity - requested_quantity
                    )

                else:
                    remaining_quantity = available_quantity

                # Store research metadata
                scenario["split"] = split

                scenario["request_template_index"] = (
                    template_index
                )

                scenario["context_template_index"] = (
                    context_template_index
                )

                scenario["reasoning_case"] = reasoning_case
                scenario["resource_count"] = resource_count
                scenario["requested_item"] = requested_item
                scenario["requested_quantity"] = requested_quantity
                scenario["available_quantity"] = available_quantity
                scenario["remaining_quantity"] = remaining_quantity

                scenario["transaction_count"] = len(
                    inventory[requested_item]["transactions"]
                )

                scenario["total_transaction_count"] = sum(
                    len(data["transactions"])
                    for data in inventory.values()
                )

                split_examples.append(scenario)

                generated_count += 1

        # Mix the different reasoning cases
        rng.shuffle(split_examples)

        dataset.extend(split_examples)

    return dataset

# =============================
# 7. Dataset Generation
# ==============================

def generate_full_dataset():
    rng = random.Random(SEED + 9)

    # Generate each narrative category
    event_dataset = generate_random_event_dataset()
    temporal_dataset = generate_random_temporal_dataset()
    character_dataset = generate_random_character_dataset()
    world_dataset = generate_random_world_state_dataset()
    inventory_dataset = generate_random_inventory_dataset()

    # Combine all five datasets
    full_dataset = (
        event_dataset
        + temporal_dataset
        + character_dataset
        + world_dataset
        + inventory_dataset
    )

    # Randomize the order of the combined dataset
    rng.shuffle(full_dataset)

    return full_dataset

# =============================
# 8. Dataset Exporting
# =============================

def export_dataset(full_dataset):
    # Verify the dataset size before exporting
    if len(full_dataset) != SAMPLE_SIZE:
        raise ValueError("Unexpected dataset size.")

    # Create the output directory if necessary
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Separate the dataset using its existing split assignments
    train_dataset = [
        scenario for scenario in full_dataset
        if scenario["split"] == "train"
    ]

    validation_dataset = [
        scenario for scenario in full_dataset
        if scenario["split"] == "validation"
    ]

    test_dataset = [
        scenario for scenario in full_dataset
        if scenario["split"] == "test"
    ]

    # Verify the split sizes
    assert len(train_dataset) == 8000
    assert len(validation_dataset) == 1000
    assert len(test_dataset) == 1000

    # Define the files to export
    datasets = {
        "full_dataset.json": full_dataset,
        "train.json": train_dataset,
        "validation.json": validation_dataset,
        "test.json": test_dataset
    }

    print("\nDataset Export Results:")

    # Export each dataset
    for filename, dataset in datasets.items():
        file_path = OUTPUT_DIR / filename

        with file_path.open("w", encoding="utf-8") as file:
            json.dump(
                dataset,
                file,
                indent=4,
                ensure_ascii=False
            )

        file_size_mb = file_path.stat().st_size / 1_000_000
        print(
            f"{filename}: "
            f"{len(dataset)} examples "
            f"({file_size_mb:.2f} MB)"
        )

    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("Dataset export completed successfully!")

# ===============================
# 9. Main
# ==============================

def main():
    print("Narrative Consistency Dataset Generation")
    print("=" * 30)

    # Generate the complete dataset
    full_dataset = generate_full_dataset()

    # Count examples by narrative category
    category_counts = Counter(
        scenario["category"]
        for scenario in full_dataset
    )

    print("\nNarrative Category Distribution:")

    for category in CATEGORIES:
        print(f"{category}: {category_counts[category]}")
    # Count examples by dataset split
    split_counts = Counter(
        scenario["split"]
        for scenario in full_dataset
    )

    print("\nDataset Split Distribution:")

    for split in ["train", "validation", "test"]:
        print(f"{split}: {split_counts[split]}")

    # Display overall generation results
    total_examples = len(full_dataset)

    print(f"\nTotal generated examples: {total_examples}")
    print(f"Planned dataset size: {SAMPLE_SIZE}")
    print(f"Progress: {total_examples / SAMPLE_SIZE:.0%}")

    # Export the dataset to JSON files
    export_dataset(full_dataset)

if __name__ == "__main__":
    main()