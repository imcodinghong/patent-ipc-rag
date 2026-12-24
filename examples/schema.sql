-- Small input tables for the in-memory example.
CREATE TABLE bibliography (
    application_number TEXT PRIMARY KEY NOT NULL,
    application_date TEXT
);
CREATE TABLE ipc (
    application_number TEXT NOT NULL,
    ipc_number TEXT
);
