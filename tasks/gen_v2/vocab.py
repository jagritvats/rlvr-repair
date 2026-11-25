"""Vocabularies for data v2. Every name here is checked against the contamination blocklist at build time
(tasks/gen_v2/contamination.py): OOD v1/v1.1, hard15, the hard OOD suite and the v1 val/test splits.

THEMES: theme -> entity table names (plural snake_case). Entity names are globally unique, so a theme's tables
never appear in another split. The table *structure* (how many tables, which is whose parent) is drawn per task.
"""
from __future__ import annotations

THEMES: list[tuple[str, list[str]]] = [
    ("dentistry", ["dental_practices", "dentists", "treatment_plans", "xray_images"]),
    ("orchestra", ["ensembles", "musicians", "sectionals", "part_assignments"]),
    ("cartography", ["map_projects", "map_layers", "layer_annotations"]),
    ("falconry", ["mews", "falcons", "hunts"]),
    ("mosaics", ["mosaic_commissions", "tile_sets", "grout_mixes", "tesserae_orders"]),
    ("locksmithing", ["lock_shops", "key_blanks", "rekey_orders"]),
    ("bakery", ["ovens", "loaves", "bake_schedules", "dough_lots"]),
    ("carpentry", ["workshops", "carpenters", "cut_lists"]),
    ("cycling", ["cycling_collectives", "riders", "ride_logs"]),
    ("tailoring", ["tailor_shops", "garments", "fittings"]),
    ("pharmacy", ["pharmacies", "dispensations", "shelf_counts"]),
    ("robotics", ["robot_cells", "robots", "fault_events"]),
    ("mining", ["mine_shafts", "drill_holes", "grade_tests"]),
    ("fishing", ["trawlers", "catches", "catch_weighings"]),
    ("forestry", ["forest_plots", "tree_tags", "growth_measurements"]),
    ("skiing", ["slopes", "ski_instructors", "ski_lessons"]),
    ("bowling", ["bowling_alleys", "lanes", "strike_logs"]),
    ("karaoke", ["karaoke_rooms", "song_queues", "room_bookings"]),
    ("messenger_network", ["dispatch_hubs", "messengers", "handoffs"]),
    ("libraries", ["library_branches", "book_copies", "checkouts"]),
    ("laundry", ["laundromats", "washers", "wash_cycles"]),
    ("printing", ["print_shops", "print_queues", "proofs"]),
    ("auto_repair", ["garages", "repair_orders", "part_requests"]),
    ("escape_rooms", ["escape_venues", "puzzles", "venue_sessions"]),
    ("floristry", ["florists", "bouquets", "flower_orders"]),
    ("tattooing", ["tattoo_parlors", "tattoo_artists", "tattoo_sessions"]),
    ("hackathons", ["hackathons", "hack_squads", "submissions"]),
    ("podcasting", ["podcasts", "episodes", "sponsor_spots"]),
    ("esports", ["esports_leagues", "lineups", "esports_fixtures"]),
    ("coworking", ["coworking_hubs", "workstations", "workstation_bookings"]),
    ("kindergarten", ["classrooms", "pupils", "daily_notes"]),
    ("wind_energy", ["wind_farms", "nacelles", "blade_checks"]),
    ("water_monitoring", ["flow_probes", "flow_reads", "leak_alerts"]),
    ("genealogy", ["family_trees", "ancestors", "census_records"]),
    ("chocolate", ["chocolatiers", "truffle_batches", "cocoa_consignments"]),
    ("surfing", ["surf_spots", "surfers", "wave_reports"]),
    ("tutoring", ["tutors", "tutoring_sessions", "homework_items"]),
    ("relocation", ["relocations", "crates", "crate_checkins"]),
    ("quarrying", ["quarries", "blasts", "rock_loads"]),
    ("greenhouses", ["greenhouses", "planters", "irrigation_events"]),
    ("dairy", ["dairy_farms", "cows", "milkings"]),
    ("poultry", ["coops", "hens", "egg_counts"]),
    ("recycling", ["recycling_yards", "bins", "bin_pickups"]),
    ("elevators", ["elevators", "elevator_visits", "fault_reports"]),
    ("hvac", ["hvac_units", "thermostats", "tech_dispatches"]),
    ("plumbing", ["plumbers", "callouts", "pipe_fittings"]),
    ("cinemas", ["cinemas", "auditoriums", "showtimes"]),
    ("circus", ["circus_companies", "acts", "act_drills"]),
    ("zoos", ["enclosures", "animals", "diet_plans"]),
    ("botanical", ["garden_beds", "plantings", "bloom_logs"]),
    ("language_school", ["language_courses", "learners", "quiz_attempts"]),
    ("driving_school", ["driving_instructors", "learner_drivers", "road_tests"]),
    ("pawnbroking", ["pawn_shops", "pawned_items", "redemptions"]),
    ("casino", ["gaming_tables", "chip_counts", "payouts"]),
    ("lotteries", ["lottery_draws", "draw_entries", "jackpots"]),
    ("distilling", ["distilleries", "stills", "cask_draws"]),
    ("coffee", ["roasteries", "green_beans", "roasts", "cuppings"]),
    ("tea", ["tea_houses", "blends", "tastings"]),
    ("creamery", ["creameries", "curd_vats", "aging_racks"]),
    ("bike_share", ["bike_docks", "bikes", "trips"]),
    ("scooters", ["scooter_zones", "scooters", "battery_swaps"]),
    ("ev_charging", ["charging_hubs", "chargers", "charge_sessions"]),
    ("road_pricing", ["pricing_gantries", "transponders", "crossings"]),
    ("harbours", ["quays", "vessels", "cargo_manifests"]),
    ("refrigeration", ["cold_rooms", "pallets", "temp_logs"]),
    ("seismology", ["seismographs", "quakes", "waveforms"]),
    ("meteorology", ["weather_masts", "forecasts", "rainfall_logs"]),
    ("glaciology", ["glaciers", "ice_cores", "core_sections"]),
    ("archaeology", ["excavations", "trenches", "artifacts"]),
    ("paleontology", ["fossil_beds", "fossils", "preparations"]),
    ("numismatics", ["coin_collections", "coins", "appraisals"]),
    ("philately", ["stamp_albums", "stamps", "valuations"]),
    ("board_game_cafes", ["game_cafes", "board_games", "game_nights"]),
    ("choirs", ["choirs", "singers", "voice_parts"]),
    ("dance", ["dance_companies", "dancers", "routines"]),
    ("martial_arts", ["dojos", "martial_students", "gradings"]),
    ("climbing", ["climbing_walls", "boulder_problems", "ascents"]),
    ("swimming", ["pools", "swimmers", "lap_times"]),
    ("rowing", ["boathouses", "rowers", "regattas"]),
    ("golf", ["golf_courses", "golfers", "tee_times"]),
    ("tennis", ["tennis_centers", "tennis_courts", "court_bookings"]),
    ("equestrian", ["stables", "horses", "farrier_visits"]),
    ("weddings", ["weddings", "invitees", "seating_charts"]),
    ("conferences", ["conferences", "talks", "speaker_slots"]),
    ("expos", ["expos", "booths", "booth_visits"]),
    ("contact_centers", ["contact_queues", "agent_shifts", "callbacks"]),
    ("notaries", ["notaries", "notarizations", "journal_entries"]),
    ("animation", ["storyboards", "shots", "shot_exports"]),
    ("game_dev", ["game_builds", "crash_reports", "hotfixes"]),
    ("app_catalog", ["mobile_apps", "app_releases", "app_ratings"]),
    ("dns", ["registrars", "domain_names", "dns_records"]),
    ("hosting", ["server_racks", "servers", "power_draws"]),
    ("cdn", ["edge_nodes", "cache_rules", "purge_requests"]),
    ("newsletters", ["newsletters", "newsletter_editions", "subscribers"]),
    ("surveys", ["surveys", "questions", "responses"]),
    ("bug_tracking", ["bug_reports", "repro_steps", "triage_comments"]),
    ("ci", ["pipelines", "build_steps", "build_artifacts"]),
    ("feature_flags", ["flag_sets", "flags", "flag_overrides"]),
    ("payroll", ["pay_periods", "pay_stubs", "deductions"]),
    ("tax", ["tax_returns", "tax_forms", "form_lines"]),
    ("accounting", ["cost_centers", "journal_lines", "reconciliations"]),
    ("budgeting", ["budgets", "budget_lines", "variances"]),
    ("grantmaking", ["grant_programs", "grant_applications", "disbursements"]),
    ("scholarships", ["scholarship_funds", "awards", "award_payments"]),
    ("alumni", ["alumni_chapters", "alumni", "reunions"]),
    ("housing_coops", ["coop_buildings", "dwelling_units", "unit_repairs"]),
    ("dorms", ["dorms", "dorm_rooms", "room_assignments"]),
    ("cabins", ["cabins", "cabin_stays", "cleaning_tasks"]),
    ("campgrounds", ["campgrounds", "pitches", "pitch_reservations"]),
    ("food_trucks", ["food_trucks", "daily_specials", "takings"]),
    ("farmers_markets", ["market_stalls", "stall_leases", "produce_crates"]),
    ("meal_kits", ["meal_kits", "kit_boxes", "box_contents"]),
    ("butchery", ["butcher_shops", "meat_cuts", "cut_orders"]),
    ("bike_repair", ["repair_benches", "bike_tuneups", "spoke_orders"]),
    ("music_lessons", ["music_teachers", "music_pupils", "practice_logs"]),
    ("photography", ["darkrooms", "photo_shoots", "contact_prints"]),
    ("perfumery", ["perfumers", "fragrances", "accords"]),
    ("glassworks", ["furnaces", "glass_vessels", "annealing_cycles"]),
    ("textile_mills", ["looms", "fabric_rolls", "dye_lots"]),
    ("shipyards", ["dry_docks", "hulls", "weld_inspections"]),
    ("aviation_mro", ["hangars", "airframes", "mro_steps"]),
    ("railway_signals", ["signal_boxes", "interlockings", "signal_faults"]),
    ("parks", ["municipal_parks", "playgrounds", "park_reservations"]),
    ("waste", ["landfills", "waste_cells", "truck_weighins"]),
    ("fire_safety", ["firehouses", "hydrants", "hydrant_tests"]),
    ("telecom", ["cell_towers", "antennas", "outage_reports"]),
    ("satellites", ["earth_terminals", "satellite_passes", "downlinks"]),
    ("biobanks", ["freezers", "aliquots", "consent_forms"]),
    ("blood_banks", ["donor_centers", "blood_units", "crossmatches"]),
    ("optometry", ["optical_shops", "optometrists", "lens_orders"]),
    ("physiotherapy", ["physio_practices", "rehab_cases", "exercise_plans"]),
    ("hearing_aids", ["audiologists", "hearing_instruments", "fitting_notes"]),
    ("charities", ["charities", "volunteers", "volunteer_timecards"]),
    ("shelters", ["shelters", "shelter_beds", "bed_nights"]),
    ("food_banks", ["food_banks", "pantry_items", "hampers"]),
    ("co_ops", ["cooperatives", "co_op_members", "patronage_dividends"]),
    ("mutual_banks", ["mutual_banks", "share_accounts", "member_repayments"]),
    ("insurance_brokers", ["broker_offices", "brokers", "premium_offers"]),
    ("mls", ["mls_boards", "agents", "showings"]),
    ("property_mgmt", ["buildings", "apartments", "rent_rolls"]),
    ("vending", ["vending_routes", "vending_machines", "refills"]),
    ("arcades", ["arcades", "arcade_cabinets", "token_counts"]),
    ("bowyers", ["bow_makers", "bows", "string_orders"]),
]

# fixed bookkeeping of each split (theme names); rebuilt deterministically in rls_v2/mig_v2 from a seeded shuffle
SPLIT_FRACTIONS = {"train": 0.74, "val": 0.10, "test": 0.16}

TENANT_COLS = ["tenant_id", "org_id", "workspace_id", "company_id", "customer_id", "client_id", "merchant_id",
               "partner_id", "tenant_key", "owner_org_id", "account_key", "realm_id", "tenant_ref", "org_key",
               "subscriber_id", "business_id"]
GUCS = ["app.current_tenant", "app.tenant_key", "app.customer_id",
        "app.merchant_id", "app.partner_id", "app.client_key", "myapp.tenant_id", "ctx.tenant", "ctx.org",
        "request.tenant_id", "request.jwt.tenant", "session.tenant", "saas.tenant_id", "saas.workspace",
        "tenancy.current", "tenancy.id", "rls.tenant", "rls.org_id", "core.tenant_id", "api.tenant",
        "app.realm", "app.business_id"]
WRONG_GUCS = ["app.current_user_id", "app.session_id", "app.actor", "app.request_id",
              "app.member_id", "app.login"]
PUBLIC_COLS = ["is_public", "published", "shared", "listed", "visible_to_all", "open_access", "is_listed",
               "public_flag"]
SCHEMAS = ["core", "appdata", "saas", "tenant_data", "biz", "ops_data", "svc", "domain", "main_app", "crm_core"]
TEXT_TENANTS = ["brightwave", "northpine", "coralbyte", "quillmark", "ironleaf", "sunmesa", "bluefjord", "redkite",
                "oakhollow", "silverfin", "maplecrest", "stonebridge", "clearpath", "novaridge", "pinegate",
                "harborview", "lumenix", "copperhill", "willowmere", "emberline", "frostpeak", "goldvale",
                "hazelnook", "jadeport", "kestrel", "larkspur", "meadowlane", "nimbusco", "orchidia", "pebblebay",
                "quartzite", "ravenhurst", "saffronix", "thistle", "umberly", "verdant", "wrenfield", "yarrowby",
                "zephyrco", "altamira", "brookside", "cindervale", "driftwood", "eastmark", "fernwood", "glenmore",
                "highcliff"]
TENANT_SUFFIXES = ["_eu", "_labs", "2", "_us", "_west", "_x"]

# column pools (name, sql type); varchar lengths are always >= 24 so probe strings fit
TEXT_COLS = ["title", "label", "name", "display_name", "code", "summary", "description", "remarks", "reference",
             "handle", "nickname", "headline", "caption", "category", "kind", "color", "location", "memo"]
INT_COLS = ["quantity", "capacity", "priority", "rank_no", "position", "score", "duration_min", "level_no",
            "attempts", "units", "seats", "floor_no", "sequence_no", "points", "tier"]
NUM_COLS = ["amount", "price", "cost", "fee", "balance", "weight_kg", "length_m", "rate", "budget", "deposit",
            "total"]
DATE_COLS = ["starts_on", "ends_on", "due_on", "scheduled_on", "opened_on", "valid_until", "checked_on"]
TS_COLS = ["created_at", "updated_at", "recorded_at", "logged_at", "closed_at"]
BOOL_COLS = ["active", "verified", "paid", "flagged", "completed", "locked", "approved"]
JSON_COLS = ["meta", "attributes", "settings", "payload", "extra"]
ARRAY_COLS = ["tags", "aliases", "keywords"]

# migration column-role pools
MIG_STATUS = [("status", ["new", "active", "paused", "closed"]), ("state", ["draft", "ready", "sent", "void"]),
              ("phase", ["intake", "review", "approved", "rejected"]),
              ("stage", ["queued", "running", "finished", "failed"]),
              ("lifecycle", ["planned", "live", "retired"]), ("condition", ["good", "fair", "poor", "scrap"]),
              ("outcome", ["pending", "accepted", "declined"]),
              ("health", ["green", "amber", "red", "unknown"])]
MIG_AMOUNT = [("total_cents", "integer"), ("amount", "numeric(12,2)"), ("fee", "numeric(9,2)"),
              ("price", "numeric(10,2)"), ("weight_g", "integer"), ("cost_cents", "bigint"),
              ("balance", "numeric(14,2)"), ("duration_s", "integer")]
MIG_UNIQ = [("ref_code", "R-"), ("slug", "s-"), ("external_ref", "ext_"), ("serial_no", "SN"), ("handle", "h_"),
            ("public_key", "pk_"), ("barcode_no", "BC"), ("tracking_no", "TN-")]
MIG_TS = ["created_at", "logged_at", "opened_at", "recorded_at", "booked_at", "received_at"]
MIG_QTY = ["quantity", "units", "attempts", "pieces", "copies", "retries", "line_items"]
MIG_EXTRA = ["notes", "comment", "remark", "annotation", "", ""]
MIG_NEWCOL_TEXT = [("channel", "'web'"), ("source", "'api'"), ("locale", "'en'"), ("currency", "'EUR'"),
                   ("timezone", "'UTC'"), ("plan_code", "'basic'"), ("origin", "'import'")]
MIG_VOLATILE = [("public_id", "uuid", "gen_random_uuid()", "gen_random_uuid()", True),
                ("synced_at", "timestamp with time zone", "clock_timestamp()", "now()", False),
                ("shard_key", "double precision", "random()", "random()", False),
                ("trace_id", "uuid", "gen_random_uuid()", "gen_random_uuid()", True),
                ("last_touched_at", "timestamp with time zone", "clock_timestamp()", "clock_timestamp()", False),
                ("row_token", "uuid", "gen_random_uuid()", "gen_random_uuid()", True),
                ("jitter", "double precision", "random()", "random()", False)]


def singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _check_unique() -> None:
    seen: dict[str, str] = {}
    for theme, ents in THEMES:
        for e in ents:
            assert e not in seen, f"entity {e} in both {seen[e]} and {theme}"
            seen[e] = theme
    names = [t for t, _ in THEMES]
    assert len(names) == len(set(names)), "duplicate theme"


_check_unique()
