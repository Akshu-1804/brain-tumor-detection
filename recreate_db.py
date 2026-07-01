from app import app, db

with app.app_context():
    db.drop_all()      # Drop all old tables
    db.create_all()    # Create fresh tables, including probs_str
    print("✅ Database fully recreated with the correct schema.")