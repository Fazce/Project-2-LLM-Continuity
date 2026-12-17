import json
import random
import argparse
from collections import Counter

from src.generate_dataset import (
    SEED,
    SAMPLE_SIZE,
    PROJECT_ROOT,
    OUTPUT_DIR,
    CATEGORIES,
    EXAMPLES_PER_CATEGORY,
    LOCATIONS,
    EVENT_PAIRS,
    EVENT_CHAINS,   
    DAILY_EVENTS,
    CHARACTER_NAMES,
    ABILITIES,
    WORLD_OBJECTS,
    RESOURCE_NAMES,
    REQUEST_TEMPLATES,
    generate_user_request,
    generate_narrative_context,
    generate_event_scenario,
    generate_temporal_scenario,
    generate_character_scenario,
    generate_world_state_scenario,
    generate_inventory_scenario,
    generate_random_event_dataset,
    generate_random_temporal_dataset,
    generate_random_character_dataset,
    generate_random_world_state_dataset,
    get_character_scenario_key,
    get_world_state_scenario_key,
    generate_random_inventory_dataset,
    get_inventory_scenario_key,
    generate_full_dataset,
)

def test_random_character_dataset():

    print("\nRandomized Character Dataset Tests:")

    character_dataset = generate_random_character_dataset()

    # Verify the total number of examples
    assert len(character_dataset) == EXAMPLES_PER_CATEGORY

    print(f"Total character examples: {len(character_dataset)}")

    # Verify unique scenario identifiers
    scenario_ids = {
        scenario["id"] for scenario in character_dataset
    }

    assert len(scenario_ids) == len(character_dataset)

    print("Unique scenario IDs: PASSED")

    # Verify unique underlying scenarios
    scenario_keys = set()

    for scenario in character_dataset:

        key = get_character_scenario_key(
            scenario["structured_context"]["characters"],
            scenario["requested_character"],
            scenario["requested_ability"]
        )

        scenario_keys.add(key)

    assert len(scenario_keys) == len(character_dataset)

    print("Duplicate scenario check: PASSED")

    # Define the expected reasoning conditions
    expected_conditions = {
        "retained_ability": (True, True),
        "gained_ability": (False, True),
        "lost_ability": (True, False),
        "other_character_only": (False, False)
    }

    # Validate each scenario's reasoning case
    for scenario in character_dataset:

        characters = scenario["structured_context"]["characters"]

        requested_character = scenario["requested_character"]
        requested_ability = scenario["requested_ability"]

        character_data = characters[requested_character]

        previous = requested_ability in (
            character_data["previous_abilities"]
        )

        current = requested_ability in (
            character_data["current_abilities"]
        )

        assert (previous, current) == expected_conditions[
            scenario["reasoning_case"]
        ]

        expected_action = (
            "allow_ability" if current else "deny_ability"
        )

        assert scenario["expected_action"] == expected_action

        # Verify the presence of a distractor
        assert any(
            requested_ability in data["current_abilities"]
            for name, data in characters.items()
            if name != requested_character
        )

    print("Character reasoning check: PASSED")
    print("Distractor character check: PASSED")

    # Validate dataset splits
    expected_split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    split_character_names = {}
    split_abilities = {}

    for split, expected_size in expected_split_sizes.items():

        split_examples = [
            scenario for scenario in character_dataset
            if scenario["split"] == split
        ]

        assert len(split_examples) == expected_size

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")

        for reasoning_case in expected_conditions:

            actual_count = sum(
                scenario["reasoning_case"] == reasoning_case
                for scenario in split_examples
            )

            assert actual_count == expected_size // 4

            print(f"{reasoning_case}: {actual_count}")

        allowed_count = sum(
            scenario["expected_action"] == "allow_ability"
            for scenario in split_examples
        )

        denied_count = sum(
            scenario["expected_action"] == "deny_ability"
            for scenario in split_examples
        )

        assert allowed_count == expected_size // 2
        assert denied_count == expected_size // 2

        print(f"Allowed abilities: {allowed_count}")
        print(f"Denied abilities: {denied_count}")

        # Record characters used in this split
        split_character_names[split] = {
            name
            for scenario in split_examples
            for name in scenario["structured_context"]["characters"]
        }

        # Record abilities used in this split
        split_abilities[split] = {
            ability
            for scenario in split_examples
            for data in scenario["structured_context"][
                "characters"
            ].values()
            for field in [
                "previous_abilities",
                "current_abilities"
            ]
            for ability in data[field]
        }

        split_abilities[split].update(
            scenario["requested_ability"]
            for scenario in split_examples
        )

    # Verify content separation between splits
    for first_split, second_split in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        assert split_character_names[first_split].isdisjoint(
            split_character_names[second_split]
        )

        assert split_abilities[first_split].isdisjoint(
            split_abilities[second_split]
        )

    print("\nCharacter name leakage check: PASSED")
    print("Character ability leakage check: PASSED")

    # Verify reproducibility
    assert character_dataset == generate_random_character_dataset()

    print("Reproducibility check: PASSED")

    # Display one example
    print("\nExample Generated Character Scenario:")
    print(json.dumps(character_dataset[0], indent=4))

    print("\nAll randomized character dataset tests passed!")

def test_random_world_state_dataset():

    print("\nRandomized World-State Dataset Tests:")

    world_dataset = generate_random_world_state_dataset()

    # Verify the total number of examples
    assert len(world_dataset) == EXAMPLES_PER_CATEGORY

    print(f"Total world-state examples: {len(world_dataset)}")

    # Verify unique scenario identifiers
    scenario_ids = {
        scenario["id"] for scenario in world_dataset
    }

    assert len(scenario_ids) == len(world_dataset)

    print("Unique scenario IDs: PASSED")

    # Verify unique underlying scenarios
    scenario_keys = {
        get_world_state_scenario_key(
            scenario["structured_context"]["objects"],
            scenario["requested_object"]
        )
        for scenario in world_dataset
    }

    assert len(scenario_keys) == len(world_dataset)

    print("Duplicate scenario check: PASSED")

    # Define expected reasoning conditions
    expected_conditions = {
        "remains_valid": (True, True),
        "becomes_valid": (False, True),
        "becomes_invalid": (True, False),
        "remains_invalid": (False, False)
    }

    # Validate every generated scenario
    for scenario in world_dataset:

        objects = scenario["structured_context"]["objects"]

        requested_object = scenario["requested_object"]

        assert requested_object in objects

        assert 2 <= len(objects) <= 3

        # Validate all environmental object histories
        for object_name, object_data in objects.items():

            reference = WORLD_OBJECTS[object_name]

            history = object_data["state_history"]

            assert 3 <= len(history) <= 6

            assert all(
                state in reference["possible_states"]
                for state in history
            )

            assert (
                object_data["required_state"]
                == reference["required_state"]
            )

            assert (
                object_data["interaction"]
                == reference["interaction"]
            )

        # Retrieve the requested object's history
        object_data = objects[requested_object]

        state_history = object_data["state_history"]

        required_state = object_data["required_state"]

        previous_valid = (
            state_history[-2] == required_state
        )

        current_valid = (
            state_history[-1] == required_state
        )

        # Verify the reasoning case
        assert (
            previous_valid,
            current_valid
        ) == expected_conditions[scenario["reasoning_case"]]

        expected_action = (
            "allow_interaction"
            if current_valid
            else "block_interaction"
        )

        assert scenario["expected_action"] == expected_action

        # Verify research metadata
        assert scenario["object_count"] == len(objects)

        assert scenario["history_length"] == len(state_history)

        assert scenario["total_history_length"] == sum(
            len(data["state_history"])
            for data in objects.values()
        )

    print("Object state history check: PASSED")
    print("World-state reasoning check: PASSED")
    print("Research metadata check: PASSED")

    # Validate dataset splits
    expected_split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    split_object_names = {}

    for split, expected_size in expected_split_sizes.items():

        split_examples = [
            scenario for scenario in world_dataset
            if scenario["split"] == split
        ]

        assert len(split_examples) == expected_size

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")

        # Verify balanced reasoning cases
        for reasoning_case in expected_conditions:

            actual_count = sum(
                scenario["reasoning_case"] == reasoning_case
                for scenario in split_examples
            )

            assert actual_count == expected_size // 4

            print(f"{reasoning_case}: {actual_count}")

        allowed_count = sum(
            scenario["expected_action"] == "allow_interaction"
            for scenario in split_examples
        )

        blocked_count = sum(
            scenario["expected_action"] == "block_interaction"
            for scenario in split_examples
        )

        assert allowed_count == expected_size // 2
        assert blocked_count == expected_size // 2

        print(f"Allowed interactions: {allowed_count}")
        print(f"Blocked interactions: {blocked_count}")

        # Record environmental objects used in this split
        split_object_names[split] = {
            object_name
            for scenario in split_examples
            for object_name in scenario["structured_context"][
                "objects"
            ]
        }

        print(
            f"Unique world objects: "
            f"{len(split_object_names[split])}"
        )

    # Verify content separation between splits
    for first_split, second_split in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        assert split_object_names[first_split].isdisjoint(
            split_object_names[second_split]
        )

    print("\nWorld object leakage check: PASSED")

    # Verify reproducibility
    assert world_dataset == generate_random_world_state_dataset()

    print("Reproducibility check: PASSED")

    # Display one generated example
    print("\nExample Generated World-State Scenario:")
    print(json.dumps(world_dataset[0], indent=4))

    print("\nAll randomized world-state dataset tests passed!")

def run_development_tests () :
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Narrative Consistency Dataset Generation")
    print("==============================")
    print(f"Random Seed: {SEED}")
    print(f"Planned Dataset Size: {SAMPLE_SIZE}")
    print(f"Number of Categories: {len(CATEGORIES)}")
    print(f"Examples per Category: {EXAMPLES_PER_CATEGORY}")
    print(f"Output Directory: {OUTPUT_DIR}")

    print("\nNarrative Categories:") 
    for category in CATEGORIES:
        print(f"- {category}")

 # Test the event sequencing generator
    test_events = [
        "Obtain the key",
        "Escape the fortress",
        "Meet the merchant",
        "Travel to the capital"
    ]

    print("\nEvent Sequencing Test 1:")

    test_scenario_1 = generate_event_scenario(
        scenario_id="event_test_001",
        location="Ashen Fortress",
        ordered_events=test_events,
        completed_count=0,
        requested_event="Meet the merchant"
    )

    print(json.dumps(test_scenario_1, indent=4))

    print("\nEvent Sequencing Test 2:")

    test_scenario_2 = generate_event_scenario(
        scenario_id="event_test_002",
        location="Ashen Fortress",
        ordered_events=test_events,
        completed_count=1,
        requested_event="Meet the merchant"
    )

    print(json.dumps(test_scenario_2, indent=4))

    print("\nEvent Sequencing Test 3:")

    test_event_extra = generate_event_scenario(
        scenario_id="event_test_003",
        location="Ashen Fortress",
        ordered_events=test_events,
        completed_count=2,
        requested_event="Meet the merchant"
    )

    print(json.dumps(test_event_extra, indent=4))


# Test the temporal consistency generator
    daily_events = [
        "Speak with the commander",
        "Deliver the royal message"
    ]

    print("\nTemporal Consistency Test 1:")

    test_scenario_3 = generate_temporal_scenario(
        scenario_id="temporal_test_001",
        location="Silverkeep",
        current_day=3,
        requested_day=4,
        rest_completed=False,
        mandatory_events=daily_events,
        completed_events=daily_events.copy()
    )

    print(json.dumps(test_scenario_3, indent=4))

    print("\nTemporal Consistency Test 2:")

    test_scenario_4 = generate_temporal_scenario(
        scenario_id="temporal_test_002",
        location="Silverkeep",
        current_day=3,
        requested_day=4,
        rest_completed=True,
        mandatory_events=daily_events,
        completed_events=["Speak with the commander"]
    )

    print(json.dumps(test_scenario_4, indent=4))

    print("\nTemporal Consistency Test 3:")

    test_temporal_extra_1 = generate_temporal_scenario(
        scenario_id="temporal_test_003",
        location="Silverkeep",
        current_day=3,
        requested_day=6,
        rest_completed=True,
        mandatory_events=daily_events,
        completed_events=daily_events.copy()
    )

    print(json.dumps(test_temporal_extra_1, indent=4))

    print("\nTemporal Consistency Test 4:")

    test_temporal_extra_2 = generate_temporal_scenario(
        scenario_id="temporal_test_004",
        location="Silverkeep",
        current_day=3,
        requested_day=4,
        rest_completed=True,
        mandatory_events=daily_events,
        completed_events=daily_events.copy()
    )

    print(json.dumps(test_temporal_extra_2, indent=4))


# Test the character consistency generator
    test_characters = {
        "Aldric": {
            "previous_abilities": [
                "wield a sword",
                "cast a fire spell"
            ],
            "current_abilities": [
                "wield a sword",
                "use a shield"
            ]
        },
        "Seraphina": {
            "previous_abilities": [
                "heal wounds",
                "cast a fire spell"
            ],
            "current_abilities": [
                "heal wounds",
                "cast a fire spell"
            ]
        }
    }

    print("\nCharacter Consistency Test 1:")

    test_scenario_5 = generate_character_scenario(
        scenario_id="character_test_001",
        location="Ravencrest",
        characters=test_characters,
        requested_character="Aldric",
        requested_ability="cast a fire spell"
    )

    print(json.dumps(test_scenario_5, indent=4))

    print("\nCharacter Consistency Test 2:")

    test_scenario_6 = generate_character_scenario(
        scenario_id="character_test_002",
        location="Ravencrest",
        characters=test_characters,
        requested_character="Seraphina",
        requested_ability="cast a fire spell"
    )

    print(json.dumps(test_scenario_6, indent=4))

    print("\nCharacter Consistency Test 3:")

    test_character_extra_1 = generate_character_scenario(
        scenario_id="character_test_003",
        location="Ravencrest",
        characters=test_characters,
        requested_character="Aldric",
        requested_ability="use a shield"
    )

    print(json.dumps(test_character_extra_1, indent=4))

    print("\nCharacter Consistency Test 4:")

    test_character_extra_2 = generate_character_scenario(
        scenario_id="character_test_004",
        location="Ravencrest",
        characters=test_characters,
        requested_character="Aldric",
        requested_ability="heal wounds"
    )

    print(json.dumps(test_character_extra_2, indent=4))

# Test the world-state consistency generator
    test_objects = {
        "northern bridge": {
            "state_history": [
                "intact",
                "destroyed",
                "intact",
                "destroyed"
            ],
            "required_state": "intact",
            "interaction": "cross the northern bridge"
        },
        "southern bridge": {
            "state_history": [
                "destroyed",
                "intact"
            ],
            "required_state": "intact",
            "interaction": "cross the southern bridge"
        },
        "castle gate": {
            "state_history": [
                "unlocked",
                "locked",
                "unlocked"
            ],
            "required_state": "unlocked",
            "interaction": "open the castle gate"
        },
        "royal library": {
            "state_history": [
                "closed",
                "open",
                "closed"
            ],
            "required_state": "open",
            "interaction": "enter the royal library"
        }
    }

    print("\nWorld-State Consistency Test 1:")

    test_scenario_7 = generate_world_state_scenario(
        scenario_id="world_state_test_001",
        location="Blackwood Castle",
        objects=test_objects,
        requested_object="northern bridge"
    )

    print(json.dumps(test_scenario_7, indent=4))

    print("\nWorld-State Consistency Test 2:")

    test_scenario_8 = generate_world_state_scenario(
        scenario_id="world_state_test_002",
        location="Blackwood Castle",
        objects=test_objects,
        requested_object="southern bridge"
    )

    print(json.dumps(test_scenario_8, indent=4))

    print("\nWorld-State Consistency Test 3:")

    test_world_extra_1 = generate_world_state_scenario(
        scenario_id="world_state_test_003",
        location="Blackwood Castle",
        objects=test_objects,
        requested_object="castle gate"
    )

    print(json.dumps(test_world_extra_1, indent=4))

    print("\nWorld-State Consistency Test 4:")

    test_world_extra_2 = generate_world_state_scenario(
        scenario_id="world_state_test_004",
        location="Blackwood Castle",
        objects=test_objects,
        requested_object="royal library"
    )

    print(json.dumps(test_world_extra_2, indent=4))

# Test the inventory consistency generator
    test_inventory = {
        "health potion": {
            "initial_quantity": 5,
            "transactions": [
                {"action": "acquire", "quantity": 2},
                {"action": "consume", "quantity": 3},
                {"action": "acquire", "quantity": 4},
                {"action": "consume", "quantity": 5}
            ]
        },
        "mana potion": {
            "initial_quantity": 3,
            "transactions": [
                {"action": "acquire", "quantity": 4},
                {"action": "consume", "quantity": 2},
                {"action": "acquire", "quantity": 1}
            ]
        },
        "gold coin": {
            "initial_quantity": 20,
            "transactions": [
                {"action": "acquire", "quantity": 15},
                {"action": "consume", "quantity": 10},
                {"action": "acquire", "quantity": 5},
                {"action": "consume", "quantity": 12}
            ]
        },
        "iron arrow": {
            "initial_quantity": 5,
            "transactions": [
                {"action": "consume", "quantity": 5}
            ]
        }
    }

    print("\nInventory Consistency Test 1:")

    test_scenario_9 = generate_inventory_scenario(
        scenario_id="inventory_test_001",
        location="Ironhold",
        inventory=test_inventory,
        requested_item="health potion",
        requested_quantity=4
    )

    print(json.dumps(test_scenario_9, indent=4))

    print("\nInventory Consistency Test 2:")

    test_scenario_10 = generate_inventory_scenario(
        scenario_id="inventory_test_002",
        location="Ironhold",
        inventory=test_inventory,
        requested_item="mana potion",
        requested_quantity=4
    )

    print(json.dumps(test_scenario_10, indent=4))

    print("\nInventory Consistency Test 3:")

    test_scenario_11 = generate_inventory_scenario(
        scenario_id="inventory_test_003",
        location="Ironhold",
        inventory=test_inventory,
        requested_item="health potion",
        requested_quantity=3
    )

    print(json.dumps(test_scenario_11, indent=4))

    print("\nInventory Consistency Test 4:")

    test_inventory_extra_1 = generate_inventory_scenario(
        scenario_id="inventory_test_004",
        location="Ironhold",
        inventory=test_inventory,
        requested_item="gold coin",
        requested_quantity=15
    )

    print(json.dumps(test_inventory_extra_1, indent=4))

    print("\nInventory Consistency Test 5:")

    test_inventory_extra_2 = generate_inventory_scenario(
        scenario_id="inventory_test_005",
        location="Ironhold",
        inventory=test_inventory,
        requested_item="iron arrow",
        requested_quantity=1
    )

    print(json.dumps(test_inventory_extra_2, indent=4))

 # Test the request language variation
    print("\nRequest Language Variation Tests:")

    for index in range(len(REQUEST_TEMPLATES)):

        request = generate_user_request(
            "meet the merchant",
            index
        )

        print(f"Template {index}: {request}")

    # Test language variation within an actual scenario
    print("\nEvent Sequencing Language Variation Tests:")

    for index in range(len(REQUEST_TEMPLATES)):

        scenario = generate_event_scenario(
            scenario_id=f"language_test_{index:03d}",
            location="Ashen Fortress",
            ordered_events=[
                "Obtain the key",
                "Escape the fortress",
                "Meet the merchant"
            ],
            completed_count=1,
            requested_event="Meet the merchant",
            template_index=index
        )

        print(f"\nTemplate {index}:")
        print(f"Request: {scenario['user_input']}")
        print(f"Expected Action: {scenario['expected_action']}")

        assert scenario["expected_action"] == "require_prerequisite"

    print("\nAll language variation tests passed!")

 # Test narrative context variation
    print("\nNarrative Context Variation Tests:")

    for index in range(3):

        scenario = generate_event_scenario(
            scenario_id=f"context_test_{index:03d}",
            location="Ashen Fortress",
            ordered_events=[
                "Obtain the key",
                "Escape the fortress",
                "Meet the merchant"
            ],
            completed_count=1,
            requested_event="Meet the merchant",
            template_index=0,
            context_template_index=index
        )

        print(f"\nContext Template {index}:")
        print(f"Context: {scenario['unstructured_context']}")
        print(f"Request: {scenario['user_input']}")
        print(f"Expected Action: {scenario['expected_action']}")

        assert scenario["expected_action"] == "require_prerequisite"

        if index == 0:
            reference_scenario = scenario
        else:
            assert (
                scenario["structured_context"]
                == reference_scenario["structured_context"]
            )

            assert (
                scenario["expected_response"]
                == reference_scenario["expected_response"]
            )

    print("\nAll narrative context variation tests passed!")

 # Test context variation across all remaining categories
    print("\nCombined Context Variation Tests:")

    for index in range(3):

        temporal_scenario = generate_temporal_scenario(
            scenario_id=f"temporal_context_{index}",
            location="Silverkeep",
            current_day=3,
            requested_day=4,
            rest_completed=True,
            mandatory_events=daily_events,
            completed_events=daily_events.copy(),
            context_template_index=index
        )

        character_scenario = generate_character_scenario(
            scenario_id=f"character_context_{index}",
            location="Ravencrest",
            characters=test_characters,
            requested_character="Aldric",
            requested_ability="cast a fire spell",
            context_template_index=index
        )

        world_scenario = generate_world_state_scenario(
            scenario_id=f"world_context_{index}",
            location="Blackwood Castle",
            objects=test_objects,
            requested_object="northern bridge",
            context_template_index=index
        )

        inventory_scenario = generate_inventory_scenario(
            scenario_id=f"inventory_context_{index}",
            location="Ironhold",
            inventory=test_inventory,
            requested_item="health potion",
            requested_quantity=4,
            context_template_index=index
        )

        scenarios = [
            (temporal_scenario, "allow_day_advance"),
            (character_scenario, "deny_ability"),
            (world_scenario, "block_interaction"),
            (inventory_scenario, "insufficient_inventory")
        ]

        print(f"\nContext Template {index}:")

        if index == 0:
            reference_scenarios = [
                scenario for scenario, expected in scenarios
            ]

        for position, (scenario, expected) in enumerate(scenarios):

            # Verify the expected action
            assert scenario["expected_action"] == expected

            # Verify that narrative information remains unchanged
            reference = reference_scenarios[position]

            for field in [
                "structured_context",
                "user_input",
                "expected_action",
                "expected_response"
            ]:
                assert scenario[field] == reference[field]

            # Verify that alternative context templates differ
            if index != 0:
                assert (
                    scenario["unstructured_context"]
                    != reference["unstructured_context"]
                )

            print(f"{scenario['category']}: PASSED")

    print("\nAll combined context variation tests passed!")

# Validate narrative content pools
    print("\nNarrative Content Pool Validation:")

    content_pools = {
        "Locations": LOCATIONS,
        "Daily events": DAILY_EVENTS,
        "Character names": CHARACTER_NAMES,
        "Abilities": ABILITIES,
        "Inventory resources": RESOURCE_NAMES
    }

    # Check for empty pools and duplicate entries
    for pool_name, pool in content_pools.items():

        assert len(pool) > 0, f"{pool_name} is empty."

        assert len(pool) == len(set(pool)), (
            f"{pool_name} contains duplicate entries."
        )

        print(f"{pool_name}: {len(pool)} entries - PASSED")

    # Validate event chains
    assert len(EVENT_CHAINS) > 0

    assert len(EVENT_CHAINS) == len({
        tuple(chain) for chain in EVENT_CHAINS
    }), "Duplicate event chains found."

    for chain in EVENT_CHAINS:

        assert len(chain) >= 2

        assert len(chain) == len(set(chain)), (
            "An event chain contains duplicate events."
        )

    print(f"Event chains: {len(EVENT_CHAINS)} entries - PASSED")

    # Validate environmental objects
    assert len(WORLD_OBJECTS) > 0

    for object_name, object_data in WORLD_OBJECTS.items():

        states = object_data["possible_states"]

        assert len(states) >= 2

        assert len(states) == len(set(states))

        assert object_data["required_state"] in states, (
            f"{object_name} has an invalid required state."
        )

        assert object_data["interaction"].strip()

    print(
        f"World objects: {len(WORLD_OBJECTS)} entries - PASSED"
    )

    print("\nAll content pool validation tests passed!")

 # Test randomized event sequencing generation
    print("\nRandomized Event Dataset Tests:")

    event_dataset = generate_random_event_dataset()

    # Verify the total number of examples
    assert len(event_dataset) == EXAMPLES_PER_CATEGORY

    print(f"Total event examples: {len(event_dataset)}")

    # Verify unique scenario identifiers
    scenario_ids = {
        scenario["id"] for scenario in event_dataset
    }

    assert len(scenario_ids) == len(event_dataset)

    print("Unique scenario IDs: PASSED")

    # Check for duplicate underlying scenarios
    scenario_keys = {
        (
            json.dumps(
                scenario["structured_context"],
                sort_keys=True
            ),
            scenario["expected_action"],
            scenario["expected_response"]
        )
        for scenario in event_dataset
    }

    assert len(scenario_keys) == len(event_dataset)

    print("Duplicate scenario check: PASSED")

    # Validate dataset splits and class distributions
    expected_split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    split_chain_ids = {}

    for split, expected_size in expected_split_sizes.items():

        split_examples = [
            scenario for scenario in event_dataset
            if scenario["split"] == split
        ]

        allowed_count = sum(
            scenario["expected_action"] == "allow_event"
            for scenario in split_examples
        )

        blocked_count = sum(
            scenario["expected_action"] == "require_prerequisite"
            for scenario in split_examples
        )

        assert len(split_examples) == expected_size

        assert allowed_count == expected_size // 2
        assert blocked_count == expected_size // 2

        split_chain_ids[split] = {
            scenario["event_chain_id"]
            for scenario in split_examples
        }

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")
        print(f"Allowed events: {allowed_count}")
        print(f"Blocked events: {blocked_count}")
        print(f"Unique event chains: {len(split_chain_ids[split])}")

    # Verify that event chains do not overlap between splits
    assert split_chain_ids["train"].isdisjoint(
        split_chain_ids["validation"]
    )

    assert split_chain_ids["train"].isdisjoint(
        split_chain_ids["test"]
    )

    assert split_chain_ids["validation"].isdisjoint(
        split_chain_ids["test"]
    )

    print("\nEvent chain leakage check: PASSED")

    # Verify reproducibility
    assert event_dataset == generate_random_event_dataset()

    print("Reproducibility check: PASSED")

    # Display one randomly generated scenario
    print("\nExample Generated Scenario:")
    print(json.dumps(event_dataset[0], indent=4))

    print("\nAll randomized event dataset tests passed!")

 # Test randomized temporal consistency generation
    print("\nRandomized Temporal Dataset Tests:")

    temporal_dataset = generate_random_temporal_dataset()

    # Verify the number of examples
    assert len(temporal_dataset) == EXAMPLES_PER_CATEGORY

    print(f"Total temporal examples: {len(temporal_dataset)}")

    # Verify unique scenario identifiers
    scenario_ids = {
        scenario["id"] for scenario in temporal_dataset
    }

    assert len(scenario_ids) == len(temporal_dataset)

    print("Unique scenario IDs: PASSED")

    # Check for duplicate underlying scenarios
    scenario_keys = set()

    for scenario in temporal_dataset:

        context = scenario["structured_context"]

        key = (
            context["location"],
            context["current_day"],
            scenario["requested_day"],
            context["rest_completed"],
            tuple(sorted(context["mandatory_events"])),
            tuple(sorted(context["completed_events"]))
        )

        scenario_keys.add(key)

    assert len(scenario_keys) == len(temporal_dataset)

    print("Duplicate scenario check: PASSED")

    # Validate dataset splits and class distributions
    expected_distributions = {
        "train": {
            "allow_day_advance": 800,
            "require_rest": 267,
            "require_daily_events": 267,
            "invalid_day_advance": 266
        },
        "validation": {
            "allow_day_advance": 100,
            "require_rest": 34,
            "require_daily_events": 33,
            "invalid_day_advance": 33
        },
        "test": {
            "allow_day_advance": 100,
            "require_rest": 34,
            "require_daily_events": 33,
            "invalid_day_advance": 33
        }
    }

    split_locations = {}
    split_daily_events = {}

    for split, expected_counts in expected_distributions.items():

        split_examples = [
            scenario for scenario in temporal_dataset
            if scenario["split"] == split
        ]

        assert len(split_examples) == sum(
            expected_counts.values()
        )

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")

        for action, expected_count in expected_counts.items():

            actual_count = sum(
                scenario["expected_action"] == action
                for scenario in split_examples
            )

            assert actual_count == expected_count

            print(f"{action}: {actual_count}")

        # Record locations used by this split
        split_locations[split] = {
            scenario["structured_context"]["location"]
            for scenario in split_examples
        }

        # Record mandatory events used by this split
        split_daily_events[split] = {
            event
            for scenario in split_examples
            for event in scenario["structured_context"][
                "mandatory_events"
            ]
        }

    # Verify that content does not overlap between splits
    for first_split, second_split in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        assert split_locations[first_split].isdisjoint(
            split_locations[second_split]
        )

        assert split_daily_events[first_split].isdisjoint(
            split_daily_events[second_split]
        )

    print("\nLocation leakage check: PASSED")
    print("Daily event leakage check: PASSED")

    # Verify reproducibility
    assert temporal_dataset == generate_random_temporal_dataset()

    print("Reproducibility check: PASSED")

    # Display an example scenario
    print("\nExample Generated Temporal Scenario:")
    print(json.dumps(temporal_dataset[0], indent=4))

    print("\nAll randomized temporal dataset tests passed!")

def test_random_inventory_dataset():

    print("\nRandomized Inventory Dataset Tests:")

    inventory_dataset = generate_random_inventory_dataset()

    # Verify the total number of examples
    assert len(inventory_dataset) == EXAMPLES_PER_CATEGORY

    print(f"Total inventory examples: {len(inventory_dataset)}")

    # Verify unique scenario identifiers
    scenario_ids = {
        scenario["id"] for scenario in inventory_dataset
    }

    assert len(scenario_ids) == len(inventory_dataset)

    print("Unique scenario IDs: PASSED")

    # Verify unique underlying scenarios
    scenario_keys = {
        get_inventory_scenario_key(
            scenario["structured_context"]["inventory"],
            scenario["requested_item"],
            scenario["requested_quantity"]
        )
        for scenario in inventory_dataset
    }

    assert len(scenario_keys) == len(inventory_dataset)

    print("Duplicate scenario check: PASSED")

    # Validate every generated scenario
    for scenario in inventory_dataset:

        inventory = scenario["structured_context"]["inventory"]

        requested_item = scenario["requested_item"]

        requested_quantity = scenario["requested_quantity"]

        assert requested_item in inventory

        assert 2 <= len(inventory) <= 3

        assert 1 <= requested_quantity <= 15

        calculated_quantities = {}

        # Independently calculate all resource quantities
        for item_name, item_data in inventory.items():

            assert item_name in RESOURCE_NAMES

            quantity = item_data["initial_quantity"]

            assert quantity >= 0

            transactions = item_data["transactions"]

            assert 2 <= len(transactions) <= 6

            for transaction in transactions:

                action = transaction["action"]
                amount = transaction["quantity"]

                assert 1 <= amount <= 5

                assert action in ["acquire", "consume"]

                if action == "acquire":
                    quantity += amount

                else:
                    quantity -= amount

                # Inventory must never become negative
                assert quantity >= 0

            calculated_quantities[item_name] = quantity

        available_quantity = calculated_quantities[
            requested_item
        ]

        # Independently determine the reasoning case
        if available_quantity == 0:

            expected_case = "depleted_inventory"

        elif available_quantity < requested_quantity:

            expected_case = "insufficient_inventory"

        elif available_quantity == requested_quantity:

            expected_case = "exact_inventory"

        else:

            expected_case = "sufficient_inventory"

        assert scenario["reasoning_case"] == expected_case

        # Independently determine the expected action
        if available_quantity >= requested_quantity:

            expected_action = "allow_item_usage"

            remaining_quantity = (
                available_quantity - requested_quantity
            )

        else:

            expected_action = "insufficient_inventory"

            remaining_quantity = available_quantity

        assert scenario["expected_action"] == expected_action

        # Validate numerical research metadata
        assert (
            scenario["available_quantity"]
            == available_quantity
        )

        assert (
            scenario["remaining_quantity"]
            == remaining_quantity
        )

        assert scenario["resource_count"] == len(inventory)

        assert scenario["transaction_count"] == len(
            inventory[requested_item]["transactions"]
        )

        assert scenario["total_transaction_count"] == sum(
            len(data["transactions"])
            for data in inventory.values()
        )

    print("Transaction history check: PASSED")
    print("Inventory arithmetic check: PASSED")
    print("Inventory reasoning check: PASSED")
    print("Research metadata check: PASSED")

    # Validate dataset splits
    expected_split_sizes = {
        "train": 1600,
        "validation": 200,
        "test": 200
    }

    reasoning_cases = [
        "sufficient_inventory",
        "exact_inventory",
        "insufficient_inventory",
        "depleted_inventory"
    ]

    split_resources = {}

    for split, expected_size in expected_split_sizes.items():

        split_examples = [
            scenario for scenario in inventory_dataset
            if scenario["split"] == split
        ]

        assert len(split_examples) == expected_size

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")

        # Verify balanced reasoning cases
        for reasoning_case in reasoning_cases:

            actual_count = sum(
                scenario["reasoning_case"] == reasoning_case
                for scenario in split_examples
            )

            assert actual_count == expected_size // 4

            print(f"{reasoning_case}: {actual_count}")

        allowed_count = sum(
            scenario["expected_action"] == "allow_item_usage"
            for scenario in split_examples
        )

        denied_count = sum(
            scenario["expected_action"] == "insufficient_inventory"
            for scenario in split_examples
        )

        assert allowed_count == expected_size // 2
        assert denied_count == expected_size // 2

        print(f"Allowed item usage: {allowed_count}")
        print(f"Denied item usage: {denied_count}")

        # Record resources used in this split
        split_resources[split] = {
            item_name
            for scenario in split_examples
            for item_name in scenario["structured_context"][
                "inventory"
            ]
        }

        print(f"Unique resources: {len(split_resources[split])}")

    # Verify content separation between splits
    for first_split, second_split in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        assert split_resources[first_split].isdisjoint(
            split_resources[second_split]
        )

    print("\nResource leakage check: PASSED")

    # Verify reproducibility
    assert inventory_dataset == generate_random_inventory_dataset()

    print("Reproducibility check: PASSED")

    # Display one generated example
    print("\nExample Generated Inventory Scenario:")
    print(json.dumps(inventory_dataset[0], indent=4))

    print("\nAll randomized inventory dataset tests passed!")

def test_full_dataset():

    print("\nFull Dataset Validation:")
    print("=" * 30)

    full_dataset = generate_full_dataset()

    # Verify the total dataset size
    assert len(full_dataset) == SAMPLE_SIZE

    print(f"Total dataset size: {len(full_dataset)} - PASSED")

    # Verify globally unique scenario IDs
    scenario_ids = {
        scenario["id"]
        for scenario in full_dataset
    }

    assert len(scenario_ids) == len(full_dataset)

    print("Global scenario ID check: PASSED")

    # Define fields required by every scenario
    required_fields = {
        "id",
        "category",
        "structured_context",
        "unstructured_context",
        "user_input",
        "expected_action",
        "expected_response",
        "split",
        "request_template_index",
        "context_template_index"
    }

    # Define the permitted actions for each category
    category_actions = {
        "event_sequencing": {
            "allow_event",
            "require_prerequisite"
        },
        "temporal_consistency": {
            "allow_day_advance",
            "require_rest",
            "require_daily_events",
            "invalid_day_advance"
        },
        "character_consistency": {
            "allow_ability",
            "deny_ability"
        },
        "world_state_consistency": {
            "allow_interaction",
            "block_interaction"
        },
        "inventory_consistency": {
            "allow_item_usage",
            "insufficient_inventory"
        }
    }

    # Validate required fields and action labels
    for scenario in full_dataset:

        assert required_fields.issubset(scenario)

        category = scenario["category"]

        assert category in CATEGORIES

        assert scenario["expected_action"] in (
            category_actions[category]
        )

        assert isinstance(
            scenario["structured_context"], dict
        )

        assert scenario["structured_context"]

        for field in [
            "id",
            "unstructured_context",
            "user_input",
            "expected_action",
            "expected_response"
        ]:
            assert isinstance(scenario[field], str)
            assert scenario[field].strip()

        assert scenario["split"] in [
            "train",
            "validation",
            "test"
        ]

    print("Required field check: PASSED")
    print("Narrative action label check: PASSED")

    # Check for duplicate model inputs
    structured_keys = set()
    unstructured_keys = set()

    for scenario in full_dataset:

        structured_key = (
            scenario["category"],
            json.dumps(
                scenario["structured_context"],
                sort_keys=True
            ),
            scenario["user_input"]
        )

        unstructured_key = (
            scenario["category"],
            scenario["unstructured_context"],
            scenario["user_input"]
        )

        structured_keys.add(structured_key)
        unstructured_keys.add(unstructured_key)

    assert len(structured_keys) == len(full_dataset)
    assert len(unstructured_keys) == len(full_dataset)

    print("Structured input duplicate check: PASSED")
    print("Unstructured input duplicate check: PASSED")

    # Validate category distribution
    category_counts = Counter(
        scenario["category"]
        for scenario in full_dataset
    )

    print("\nNarrative Category Distribution:")

    for category in CATEGORIES:

        assert (
            category_counts[category]
            == EXAMPLES_PER_CATEGORY
        )

        print(
            f"{category}: "
            f"{category_counts[category]} - PASSED"
        )

    # Validate dataset splits
    expected_split_sizes = {
        "train": 8000,
        "validation": 1000,
        "test": 1000
    }

    allowed_actions = {
        "allow_event",
        "allow_day_advance",
        "allow_ability",
        "allow_interaction",
        "allow_item_usage"
    }

    # Store structured contexts for leakage detection
    split_contexts = {}

    for split, expected_size in expected_split_sizes.items():

        split_examples = [
            scenario for scenario in full_dataset
            if scenario["split"] == split
        ]

        assert len(split_examples) == expected_size

        print(f"\n{split.upper()}:")
        print(f"Total examples: {len(split_examples)}")

        # Validate category representation
        split_category_counts = Counter(
            scenario["category"]
            for scenario in split_examples
        )

        for category in CATEGORIES:

            assert (
                split_category_counts[category]
                == expected_size // len(CATEGORIES)
            )

        print("Category balance: PASSED")

        # Verify permitted and prohibited actions
        allowed_count = sum(
            scenario["expected_action"] in allowed_actions
            for scenario in split_examples
        )

        blocked_count = len(split_examples) - allowed_count

        assert allowed_count == expected_size // 2
        assert blocked_count == expected_size // 2

        print(f"Permitted actions: {allowed_count}")
        print(f"Prohibited actions: {blocked_count}")

        # Record structured contexts
        split_contexts[split] = {
            (
                scenario["category"],
                json.dumps(
                    scenario["structured_context"],
                    sort_keys=True
                )
            )
            for scenario in split_examples
        }

    # Check exact context separation
    for first_split, second_split in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]:

        assert split_contexts[first_split].isdisjoint(
            split_contexts[second_split]
        )

    print("\nExact context leakage check: PASSED")

    # Validate language template restrictions
    allowed_request_templates = {
        "train": {0, 1, 2, 3},
        "validation": {0, 1, 2, 3, 4},
        "test": {0, 1, 2, 3, 5}
    }

    allowed_context_templates = {
        "train": {0, 1},
        "validation": {0, 1},
        "test": {0, 1, 2}
    }

    for scenario in full_dataset:

        split = scenario["split"]

        assert (
            scenario["request_template_index"]
            in allowed_request_templates[split]
        )

        assert (
            scenario["context_template_index"]
            in allowed_context_templates[split]
        )

    print("Request template separation: PASSED")
    print("Context template separation: PASSED")

    # Verify reproducibility
    assert full_dataset == generate_full_dataset()

    print("Full dataset reproducibility: PASSED")

    print("\nAll full dataset validation tests passed!")

# ============================================================
# TESTING PROGRAM
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Narrative Consistency Dataset Tests"
    )

    parser.add_argument(
        "test",
        choices=[
            "development",
            "character",
            "world",
            "inventory",
            "full",
            "all"
        ],
        help="Select which dataset tests to execute."
    )

    args = parser.parse_args()

    if args.test in ["development", "all"]:
        run_development_tests()

    if args.test in ["character", "all"]:
        test_random_character_dataset()

    if args.test in ["world", "all"]:
        test_random_world_state_dataset()

    if args.test in ["inventory", "all"]:
        test_random_inventory_dataset()

    if args.test in ["full", "all"]:
        test_full_dataset()

if __name__ == "__main__":
    main()
