#!/usr/bin/env python3
"""
Database Schema Fix for Pipeline System
Adds missing columns to pipeline_runs and articles tables
"""

import os
import psycopg2
from psycopg2.extras import Json

# Database configuration
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://sentiment_user:haseeb123@localhost:5432/sentiment_db"
)

def fix_pipeline_runs_table():
    """Add missing columns to pipeline_runs table"""
    
    print("=" * 70)
    print("  FIXING PIPELINE_RUNS TABLE")
    print("=" * 70)
    
    conn = None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = True
        cur = conn.cursor()
        
        # Check current schema
        print("\n1. Checking current schema...")
        cur.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns 
            WHERE table_name = 'pipeline_runs'
            ORDER BY ordinal_position
        """)
        
        existing_columns = {row[0]: row[1] for row in cur.fetchall()}
        print(f"   ✓ Found {len(existing_columns)} existing columns")
        
        # Define required columns
        required_columns = {
            'summary': 'JSONB DEFAULT \'{}\'::jsonb',
            'config': 'JSONB DEFAULT \'{}\'::jsonb',
            'updated_at': 'TIMESTAMP DEFAULT NOW()',
            'error_message': 'TEXT',
            'urls_count': 'INTEGER DEFAULT 0'
        }
        
        # Add missing columns
        print("\n2. Adding missing columns...")
        added = 0
        
        for column_name, column_def in required_columns.items():
            if column_name not in existing_columns:
                sql = f"ALTER TABLE pipeline_runs ADD COLUMN {column_name} {column_def}"
                
                try:
                    cur.execute(sql)
                    print(f"   ✓ Added: {column_name}")
                    added += 1
                except Exception as e:
                    print(f"   ✗ Failed to add {column_name}: {e}")
            else:
                print(f"   ○ Already exists: {column_name}")
        
        print(f"\n   Summary: Added {added} new columns")
        
        # Verify final schema
        print("\n3. Final schema:")
        cur.execute("""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns 
            WHERE table_name = 'pipeline_runs'
            ORDER BY ordinal_position
        """)
        
        print("   " + "-" * 60)
        for row in cur.fetchall():
            nullable = "NULL" if row[2] == "YES" else "NOT NULL"
            print(f"   {row[0]:<25} {row[1]:<20} {nullable}")
        print("   " + "-" * 60)
        
        cur.close()
        return True
        
    except Exception as e:
        print(f"\n   ✗ Error: {e}")
        return False
    finally:
        if conn:
            conn.close()


def fix_articles_table():
    """Add missing columns to articles table"""
    
    print("\n" + "=" * 70)
    print("  FIXING ARTICLES TABLE")
    print("=" * 70)
    
    conn = None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = True
        cur = conn.cursor()
        
        # Check current schema
        print("\n1. Checking current schema...")
        cur.execute("""
            SELECT column_name, data_type
            FROM information_schema.columns 
            WHERE table_name = 'articles'
            ORDER BY ordinal_position
        """)
        
        existing_columns = {row[0]: row[1] for row in cur.fetchall()}
        print(f"   ✓ Found {len(existing_columns)} existing columns")
        
        # Define required columns
        required_columns = {
            'language': "VARCHAR(10) DEFAULT 'en'",
            'chunk_id': 'INTEGER',
            'parent_id': 'VARCHAR(255)',
            'source': 'VARCHAR(255)',
            'engagement_score': 'INTEGER DEFAULT 0'
        }
        
        # Add missing columns
        print("\n2. Adding missing columns...")
        added = 0
        
        for column_name, column_def in required_columns.items():
            if column_name not in existing_columns:
                sql = f"ALTER TABLE articles ADD COLUMN {column_name} {column_def}"
                
                try:
                    cur.execute(sql)
                    print(f"   ✓ Added: {column_name}")
                    added += 1
                except Exception as e:
                    print(f"   ✗ Failed to add {column_name}: {e}")
            else:
                print(f"   ○ Already exists: {column_name}")
        
        print(f"\n   Summary: Added {added} new columns")
        
        # Verify final schema
        print("\n3. Final schema:")
        cur.execute("""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns 
            WHERE table_name = 'articles'
            ORDER BY ordinal_position
        """)
        
        print("   " + "-" * 60)
        for row in cur.fetchall():
            nullable = "NULL" if row[2] == "YES" else "NOT NULL"
            print(f"   {row[0]:<25} {row[1]:<20} {nullable}")
        print("   " + "-" * 60)
        
        cur.close()
        return True
        
    except Exception as e:
        print(f"\n   ✗ Error: {e}")
        return False
    finally:
        if conn:
            conn.close()


def verify_database():
    """Verify all tables and columns are correct"""
    
    print("\n" + "=" * 70)
    print("  VERIFICATION")
    print("=" * 70)
    
    conn = None
    try:
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()
        
        # Check tables exist
        print("\n1. Checking tables...")
        cur.execute("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public'
            ORDER BY table_name
        """)
        
        tables = [row[0] for row in cur.fetchall()]
        print(f"   ✓ Found {len(tables)} tables: {', '.join(tables)}")
        
        # Check critical columns
        print("\n2. Checking critical columns...")
        
        critical_checks = [
            ('pipeline_runs', 'summary', 'JSONB'),
            ('pipeline_runs', 'config', 'JSONB'),
            ('pipeline_runs', 'updated_at', 'TIMESTAMP'),
            ('articles', 'language', 'VARCHAR'),
            ('articles', 'source', 'VARCHAR'),
        ]
        
        all_ok = True
        for table, column, expected_type in critical_checks:
            cur.execute("""
                SELECT data_type 
                FROM information_schema.columns 
                WHERE table_name = %s AND column_name = %s
            """, (table, column))
            
            result = cur.fetchone()
            if result:
                actual_type = result[0].upper()
                status = "✓" if expected_type.upper() in actual_type else "⚠"
                print(f"   {status} {table}.{column}: {actual_type}")
            else:
                print(f"   ✗ {table}.{column}: MISSING")
                all_ok = False
        
        # Count records
        print("\n3. Record counts...")
        for table in ['pipeline_runs', 'articles']:
            if table in tables:
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                count = cur.fetchone()[0]
                print(f"   {table}: {count} records")
        
        cur.close()
        
        print("\n" + "=" * 70)
        if all_ok:
            print("  ✅ DATABASE IS READY!")
        else:
            print("  ⚠️  SOME ISSUES FOUND - CHECK ABOVE")
        print("=" * 70)
        
        return all_ok
        
    except Exception as e:
        print(f"\n   ✗ Verification failed: {e}")
        return False
    finally:
        if conn:
            conn.close()


def main():
    """Main function to fix all schema issues"""
    
    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "DATABASE SCHEMA FIX UTILITY" + " " * 26 + "║")
    print("╚" + "=" * 68 + "╝")
    
    print("\nThis script will:")
    print("  • Add missing 'summary' column to pipeline_runs")
    print("  • Add missing 'config' column if needed")
    print("  • Add missing columns to articles table")
    print("  • Verify the schema is correct")
    
    input("\nPress ENTER to continue or Ctrl+C to cancel...")
    
    try:
        # Fix pipeline_runs table
        success1 = fix_pipeline_runs_table()
        
        # Fix articles table
        success2 = fix_articles_table()
        
        # Verify everything
        print()
        verified = verify_database()
        
        print("\n" + "=" * 70)
        if success1 and success2 and verified:
            print("  ✅ ALL FIXES APPLIED SUCCESSFULLY!")
            print("=" * 70)
            print("\n📋 Next steps:")
            print("   1. Restart your Celery worker")
            print("   2. Restart your API server (if running)")
            print("   3. Try running your pipeline again")
            print("\n   The pipeline should now complete successfully! 🎉")
        else:
            print("  ⚠️  SOME ISSUES OCCURRED")
            print("=" * 70)
            print("\n📋 Troubleshooting:")
            print("   • Check PostgreSQL is running")
            print("   • Verify database credentials in DATABASE_URL")
            print("   • Check the error messages above")
        print()
        
    except KeyboardInterrupt:
        print("\n\n❌ Cancelled by user")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()