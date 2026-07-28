import os
import csv
import datetime
import pandas as pd

class AttendanceManager:
    def __init__(self, log_dir='data/attendance_logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
    def _get_log_file_path(self, date=None):
        """Get the path to the log file for a specific date"""
        if date is None:
            date = datetime.date.today()
            
        filename = f"attendance_{date.strftime('%Y%m%d')}.csv"
        return os.path.join(self.log_dir, filename)
        
    def mark_attendance(self, user_id, name):
        """Mark attendance for a user"""
        now = datetime.datetime.now()
        log_file = self._get_log_file_path()
        
        # Check if the user has already been marked today
        if os.path.exists(log_file):
            df = pd.read_csv(log_file)
            if df['user_id'].astype(str).eq(str(user_id)).any():
                # User already marked, update last seen time
                df.loc[df['user_id'].astype(str) == str(user_id), 'last_seen'] = now.strftime('%H:%M:%S')
                df.to_csv(log_file, index=False)
                return "Updated", now
        else:
            # Create the file with headers if it doesn't exist
            df = pd.DataFrame(columns=['user_id', 'name', 'first_seen', 'last_seen'])
            
        # Add new attendance record
        new_record = {
            'user_id': user_id,
            'name': name,
            'first_seen': now.strftime('%H:%M:%S'),
            'last_seen': now.strftime('%H:%M:%S')
        }
        
        df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)
        df.to_csv(log_file, index=False)
        
        return "Marked", now
        
    def get_daily_attendance(self, date=None):
        """Get attendance records for a specific date"""
        log_file = self._get_log_file_path(date)
        
        if not os.path.exists(log_file):
            return pd.DataFrame(columns=['user_id', 'name', 'first_seen', 'last_seen'])
            
        return pd.read_csv(log_file)
        
    def get_attendance_report(self, start_date=None, end_date=None):
        """Generate attendance report for a date range"""
        if start_date is None:
            start_date = datetime.date.today() - datetime.timedelta(days=30)
            
        if end_date is None:
            end_date = datetime.date.today()
            
        date_range = [start_date + datetime.timedelta(days=x) for x in range((end_date - start_date).days + 1)]
        
        report = {}
        
        for date in date_range:
            attendance = self.get_daily_attendance(date)
            if not attendance.empty:
                report[date.strftime('%Y-%m-%d')] = attendance.to_dict('records')
                
        return report
